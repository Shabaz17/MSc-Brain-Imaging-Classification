#!/usr/bin/env python3
"""Brain tumour CT + MRI: one-file, end-to-end research demonstration.

INSTALL (in a Colab cell):
    !pip -q install 'tensorflow>=2.16,<3' kagglehub pandas scikit-learn pillow matplotlib

RUN (upload this file to Colab, enable a GPU, then use a new cell):
    !python /content/brain_tumor_pipeline.py --epochs 10 --batch-size 32

LOCAL DATA (skip Kaggle download):
    python brain_tumor_pipeline.py --data-dir '/path/to/extracted/dataset'

SPLIT ONLY (do not train yet):
    python brain_tumor_pipeline.py --split-only

EXPECTED DATA: CT and MRI folders, each containing Healthy and Tumor folders.
Extra wrapper folders are supported; unfamiliar labels cause a clear error.
Custom modality folders can be set with --ct-dir and --mri-dir together.

WHAT THIS FILE DOES:
  1. Download or locate the complete dataset.
  2. Inventory and validate all supported images; flag unexpected labels.
  3. Keep byte-identical duplicates in one split; stop on metadata conflicts.
  4. Make approximate 70/15/15 splits stratified by class AND scan modality.
  5. Save split folders and a reproducible CSV manifest.
  6. Train SimpleCNN, MobileNetV2 and ResNet50 on exactly the same training set.
  7. Compare VALIDATION metrics; choose highest validation macro-F1.
  8. Evaluate only the selected model on the untouched test set.
  9. Save models, tables, per-modality scores and presentation-ready plots.

LIMITATIONS:
  * Image-level research split, NOT verified patient-level separation.
  * Byte hashes do NOT detect near-duplicates, re-encoded images or related slices.
  * Both modalities are pooled as individual images, NOT paired CT/MRI fusion.
  * No diagnostic/clinical claims. External and patient-level validation needed.
  * Full training has NOT been executed by the author of this generated script.

Implementation references:
  https://keras.io/guides/transfer_learning/
  https://keras.io/api/applications/mobilenet/mobilenet_models/
  https://keras.io/api/applications/resnet/resnet_models/
  https://scikit-learn.org/stable/common_pitfalls.html
"""

# ============================================================================
# PART 1 — Settings and command-line options
# Change options in your run command rather than editing the training logic.
# ============================================================================
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time
from datetime import datetime, timezone

DATASET = "murtozalikhon/brain-tumor-multimodal-image-ct-and-mri"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
CLASS_NAMES = ["healthy", "tumor"]  # Tumour is explicitly the positive class: 1.
LABEL_MAP = {
    "healthy": "healthy", "normal": "healthy", "notumor": "healthy",
    "notumour": "healthy", "nontumor": "healthy", "nontumour": "healthy",
    "tumor": "tumor", "tumour": "tumor",
}
MODEL_NAMES = ["SimpleCNN", "MobileNetV2", "ResNet50"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, help="Extracted dataset root; otherwise download.")
    parser.add_argument("--ct-dir", type=Path, help="Exact CT directory (use with --mri-dir).")
    parser.add_argument("--mri-dir", type=Path, help="Exact MRI directory (use with --ct-dir).")
    parser.add_argument("--output-dir", type=Path, default=Path("brain_tumor_runs"))
    parser.add_argument("--epochs", type=int, default=10, help="Maximum epochs per model.")
    parser.add_argument("--batch-size", type=int, default=32, help="Use 16 or 8 if GPU memory is low.")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-only", action="store_true")
    args = parser.parse_args()
    if bool(args.ct_dir) != bool(args.mri_dir):
        parser.error("Provide --ct-dir and --mri-dir together.")
    if min(args.epochs, args.batch_size) < 1 or args.image_size < 64:
        parser.error("Epochs/batch size must be positive; image size must be at least 64.")
    return args


def load_dependencies():
    # Import after argument parsing, so --help works even without TensorFlow.
    global np, pd, tf, Image, ImageOps, plt
    try:
        import numpy as np
        import pandas as pd
        import tensorflow as tf
        from PIL import Image, ImageOps
        import matplotlib
        matplotlib.use("Agg")  # Save PNGs even when no desktop display is available.
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise SystemExit(
            f"Missing dependency: {error}\nInstall with:\n"
            "pip install 'tensorflow>=2.16,<3' kagglehub pandas scikit-learn pillow matplotlib"
        ) from error


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def normalise(text):
    return "".join(char for char in text.lower() if char.isalnum())


# ============================================================================
# PART 2 — Download and find CT/MRI directories
# kagglehub may ask for Kaggle authentication/consent in some environments.
# ============================================================================
def locate_modalities(args):
    if args.ct_dir:
        folders = {"CT": args.ct_dir.expanduser().resolve(),
                   "MRI": args.mri_dir.expanduser().resolve()}
    else:
        if args.data_dir:
            root = args.data_dir.expanduser().resolve()
        else:
            import kagglehub
            root = Path(kagglehub.dataset_download(DATASET)).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Dataset root does not exist: {root}")
        aliases = {
            "CT": {"ct", "ctimages", "braintumorctscanimages"},
            "MRI": {"mri", "mriimages", "braintumormriimages"},
        }
        directories = [root] + sorted(p for p in root.rglob("*") if p.is_dir())
        folders = {}
        for modality, names in aliases.items():
            matches = [p for p in directories if normalise(p.name) in names]
            if len(matches) != 1:
                tree = "\n".join(str(p.relative_to(root)) for p in directories[:60])
                raise ValueError(
                    f"Cannot uniquely locate {modality}: {matches}\nFolders:\n{tree}\n"
                    "Specify --ct-dir and --mri-dir explicitly."
                )
            folders[modality] = matches[0]
    for folder in folders.values():
        if not folder.is_dir():
            raise FileNotFoundError(folder)
    ct, mri = folders["CT"], folders["MRI"]
    if ct == mri or ct in mri.parents or mri in ct.parents:
        raise ValueError("CT and MRI folders must be separate, non-nested directories.")
    print("\nDataset folders:", folders)
    return folders


# ============================================================================
# PART 3 — Inventory, class mapping, image validation and duplicate hashes
# No unknown class or unreadable supported image is silently discarded.
# ============================================================================
def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inventory_images(folders, run_dir):
    rows, errors = [], []
    for modality, root in folders.items():
        paths = sorted(p for p in root.rglob("*")
                       if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if not paths:
            raise ValueError(f"No supported images found in {root}")
        print(f"Checking {len(paths)} {modality} images...")
        for path in paths:
            # Read class names from containing folders, not from filenames.
            parent_names = path.relative_to(root).parts[:-1]
            labels = {LABEL_MAP[normalise(name)] for name in parent_names
                      if normalise(name) in LABEL_MAP}
            if len(labels) != 1:
                errors.append({"source_path": str(path),
                               "error": f"Expected one recognised class; found {labels}"})
                continue
            try:
                with Image.open(path) as image:
                    image.load()  # Fully decode now; do not discover bad images mid-training.
                    if getattr(image, "n_frames", 1) != 1:
                        raise ValueError("Multi-frame image: explicit slice handling required.")
                    width, height = image.size
                rows.append({"source_path": str(path), "modality": modality,
                             "label": next(iter(labels)), "sha256": sha256_file(path),
                             "width": width, "height": height})
            except Exception as error:
                errors.append({"source_path": str(path), "error": str(error)})
    if errors:
        pd.DataFrame(errors).to_csv(run_dir / "inventory_errors.csv", index=False)
        raise ValueError(
            "Unrecognised labels/unreadable images detected. See inventory_errors.csv; "
            "resolve them before splitting. Add exact class aliases to LABEL_MAP if appropriate."
        )
    frame = pd.DataFrame(rows)
    frame["y"] = frame["label"].map({"healthy": 0, "tumor": 1})
    counts = pd.crosstab(frame["modality"], frame["label"])
    print("\nActual source counts:\n", counts.to_string())
    counts.to_csv(run_dir / "source_counts.csv")
    expected = {(modality, label) for modality in ("CT", "MRI") for label in CLASS_NAMES}
    if set(zip(frame["modality"], frame["label"])) != expected:
        raise ValueError("Both CT and MRI must each contain healthy and tumor images.")
    # Identical bytes assigned contradictory metadata need manual review.
    consistency = frame.groupby("sha256")[["label", "modality"]].nunique()
    conflicts = consistency.index[consistency.gt(1).any(axis=1)]
    if len(conflicts):
        frame[frame["sha256"].isin(conflicts)].to_csv(
            run_dir / "duplicate_conflicts.csv", index=False)
        raise ValueError("Conflicting duplicate labels/modalities; see duplicate_conflicts.csv.")
    duplicates = frame[frame.duplicated("sha256", keep=False)]
    duplicates.to_csv(run_dir / "identical_duplicates.csv", index=False)
    print(f"Total images: {len(frame)}; unique byte hashes: {frame.sha256.nunique()}")
    print("Identical copies are retained but kept within one split.")
    return frame


# ============================================================================
# PART 4 — Fixed 70% train / 15% validation / 15% test assignment
# Stratify by modality + class; assign duplicate groups together.
# Patient IDs are not inferred. This remains an image-level split.
# ============================================================================
def assign_splits(frame, seed):
    from sklearn.model_selection import train_test_split
    groups = frame.drop_duplicates("sha256").copy()
    groups["stratum"] = groups["modality"] + "_" + groups["label"]
    try:
        train, remaining = train_test_split(
            groups, test_size=0.30, stratify=groups["stratum"], random_state=seed)
        validation, test = train_test_split(
            remaining, test_size=0.50, stratify=remaining["stratum"], random_state=seed)
    except ValueError as error:
        raise ValueError(f"Not enough unique groups per class/modality for this split: {error}") from error
    assignments = pd.concat([
        train[["sha256"]].assign(split="train"),
        validation[["sha256"]].assign(split="validation"),
        test[["sha256"]].assign(split="test"),
    ], ignore_index=True)
    result = frame.merge(assignments, on="sha256", validate="many_to_one")
    assert len(result) == len(frame)
    assert result.groupby("sha256")["split"].nunique().max() == 1
    for split in ("train", "validation", "test"):
        present = set(zip(result.loc[result.split == split, "modality"],
                          result.loc[result.split == split, "label"]))
        if present != {(m, c) for m in ("CT", "MRI") for c in CLASS_NAMES}:
            raise ValueError(f"{split} is missing a class/modality combination.")
    return result


# ============================================================================
# PART 5 — Materialise split folders and save exact image assignments
# Convert supported formats to RGB PNG for uniform TensorFlow decoding.
# Originals remain unchanged. CT/MRI are pooled, not patient-paired inputs.
# ============================================================================
def write_split_images(frame, run_dir):
    split_root = run_dir / "split_data"
    for split in ("train", "validation", "test"):
        for label in CLASS_NAMES:
            (split_root / split / label).mkdir(parents=True, exist_ok=True)
    destinations = []
    for index, row in frame.iterrows():
        destination = split_root / row["split"] / row["label"] / (
            f"{row['modality']}_{index:06d}.png")
        with Image.open(row["source_path"]) as image:
            ImageOps.exif_transpose(image).convert("RGB").save(destination)
        destinations.append(str(destination.resolve()))
    result = frame.copy()
    result["path"] = destinations
    result.to_csv(run_dir / "split_manifest.csv", index=False)
    counts = pd.crosstab(result["split"], [result["modality"], result["label"]]).reindex(
        ["train", "validation", "test"])
    counts.to_csv(run_dir / "split_counts.csv")
    print("\nSaved split counts:\n", counts.to_string())
    print("\nActual image percentages (duplicate groups can shift these slightly):")
    print(result["split"].value_counts(normalize=True).mul(100).round(2).to_string())
    return result


# ============================================================================
# PART 6 — TensorFlow input pipelines
# Shuffle TRAIN only. Validation/test retain manifest order for metric alignment.
# Resize with padding to retain aspect ratio. Model-specific scaling is in model.
# ============================================================================
def make_dataset(frame, args, training=False):
    paths = frame["path"].astype(str).to_numpy()
    labels = frame["y"].to_numpy(dtype="float32")
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        dataset = dataset.shuffle(len(frame), seed=args.seed, reshuffle_each_iteration=True)
    def load_image(path, label):
        image = tf.io.decode_png(tf.io.read_file(path), channels=3)
        image = tf.image.resize_with_pad(
            image, args.image_size, args.image_size, antialias=True)
        image = tf.ensure_shape(image, [args.image_size, args.image_size, 3])
        return tf.cast(image, tf.float32), tf.reshape(label, [1])
    options = tf.data.Options()
    options.experimental_deterministic = True
    dataset = dataset.with_options(options)
    return dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE).batch(
        args.batch_size).prefetch(tf.data.AUTOTUNE)


# ============================================================================
# PART 7 — Three models with their correct preprocessing
# Transfer models use ImageNet weights with FROZEN backbones (no fine-tuning).
# Augmentation occurs only in training; no augmentation in validation/testing.
# ============================================================================
def build_model(name, args):
    layers = tf.keras.layers
    inputs = layers.Input((args.image_size, args.image_size, 3), name="rgb_0_to_255")
    augmentation = tf.keras.Sequential([
        layers.RandomRotation(0.03, fill_mode="constant", seed=args.seed),
        layers.RandomZoom(0.05, fill_mode="constant", seed=args.seed + 1),
    ], name="training_only_augmentation")
    x = augmentation(inputs)
    if name == "SimpleCNN":
        x = layers.Rescaling(1.0 / 255)(x)
        for filters in (32, 64, 128):
            x = layers.Conv2D(filters, 3, strides=2, padding="same", activation="relu")(x)
            x = layers.MaxPooling2D()(x)
        x = layers.GlobalAveragePooling2D()(x)
    elif name == "MobileNetV2":
        # MobileNetV2 expects values in [-1, 1], NOT simple [0, 1] scaling.
        x = layers.Rescaling(1.0 / 127.5, offset=-1)(x)
        base = tf.keras.applications.MobileNetV2(
            include_top=False, weights="imagenet",
            input_shape=(args.image_size, args.image_size, 3))
        base.trainable = False
        x = base(x, training=False)
        x = layers.GlobalAveragePooling2D()(x)
    elif name == "ResNet50":
        # Official ResNet preprocessing: RGB -> BGR, then ImageNet mean subtraction.
        x = tf.keras.applications.resnet50.preprocess_input(x)
        base = tf.keras.applications.ResNet50(
            include_top=False, weights="imagenet",
            input_shape=(args.image_size, args.image_size, 3))
        base.trainable = False
        x = base(x, training=False)
        x = layers.GlobalAveragePooling2D()(x)
    else:
        raise ValueError(name)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4, seed=args.seed + 2)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="tumor_probability")(x)
    model = tf.keras.Model(inputs, outputs, name=name)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy", metrics=["accuracy"])
    return model


# ============================================================================
# PART 8 — Metrics and plots
# Fixed threshold = 0.5 throughout. Macro-F1 gives both classes equal weight.
# Per-modality metrics are diagnostics, not proof that shortcuts are absent.
# ============================================================================
def calculate_metrics(y_true, probabilities):
    from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                 f1_score, roc_auc_score, confusion_matrix)
    y_true = np.asarray(y_true, dtype=int)
    predicted = (np.asarray(probabilities) >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "tumor_precision": float(precision_score(y_true, predicted, zero_division=0)),
        "tumor_recall": float(recall_score(y_true, predicted, zero_division=0)),
        "tumor_f1": float(f1_score(y_true, predicted, zero_division=0)),
        "macro_f1": float(f1_score(y_true, predicted, labels=[0, 1],
                                   average="macro", zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "roc_auc": float(roc_auc_score(y_true, probabilities)) if len(set(y_true)) == 2 else None,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def modality_metrics(frame, probabilities, model_name):
    rows = []
    for modality in ("CT", "MRI"):
        mask = frame["modality"].eq(modality).to_numpy()
        rows.append({"model": model_name, "modality": modality,
                     **calculate_metrics(frame.loc[mask, "y"], probabilities[mask])})
    return rows


def save_history_plot(history, name, destination):
    epochs = range(1, len(history["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, key, title in zip(axes, ["accuracy", "loss"], ["Accuracy", "Loss"]):
        axis.plot(epochs, history[key], label="Train")
        axis.plot(epochs, history["val_" + key], label="Validation")
        axis.set(xlabel="Epoch", ylabel=title, title=f"{name}: {title}")
        axis.legend()
    fig.tight_layout()
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def save_comparison_plot(results, destination):
    columns = ["accuracy", "macro_f1", "tumor_recall", "specificity"]
    axis = results.set_index("model")[columns].plot.bar(figsize=(11, 5), ylim=(0, 1.05))
    axis.set(title="Validation model comparison — NOT test performance", ylabel="Score", xlabel="")
    axis.tick_params(axis="x", labelrotation=0)
    axis.legend(title="Metric", loc="lower right")
    axis.figure.tight_layout()
    axis.figure.savefig(destination, dpi=160)
    plt.close(axis.figure)


# ============================================================================
# PART 9 — Train all three and compare ONLY on validation data
# Same split, image resolution, augmentation and maximum epochs for all models.
# Checkpoint epoch is chosen by validation loss. Final architecture by macro-F1.
# Class weights are calculated from training labels only.
# ============================================================================
def train_and_compare(parts, args, run_dir):
    from sklearn.utils.class_weight import compute_class_weight
    train_ds = make_dataset(parts["train"], args, training=True)
    val_ds = make_dataset(parts["validation"], args)
    weights = compute_class_weight(
        class_weight="balanced", classes=np.array([0, 1]), y=parts["train"]["y"].to_numpy())
    class_weights = {i: float(value) for i, value in enumerate(weights)}
    save_json(run_dir / "class_weights.json", class_weights)
    models_dir = run_dir / "models"
    models_dir.mkdir()
    results, per_modality = [], []
    for name in MODEL_NAMES:
        print(f"\n{'=' * 65}\nTRAINING: {name}\n{'=' * 65}")
        tf.keras.backend.clear_session()
        gc.collect()
        tf.keras.utils.set_random_seed(args.seed)
        model = build_model(name, args)
        with (models_dir / f"{name}_architecture.txt").open(
        "w", encoding="utf-8", errors="replace") as file:
            model.summary(print_fn=lambda text, **kwargs: file.write(text + "\n"))
        total_parameters = int(model.count_params())
        trainable_parameters = int(sum(np.prod(weight.shape) for weight in model.trainable_weights))
        checkpoint = models_dir / f"{name}.keras"
        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(str(checkpoint), monitor="val_loss", save_best_only=True),
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2, factor=0.5, min_lr=1e-6),
            tf.keras.callbacks.CSVLogger(str(run_dir / f"{name}_training_log.csv")),
            tf.keras.callbacks.TerminateOnNaN(),
        ]
        start = time.perf_counter()
        history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs,
                            class_weight=class_weights, callbacks=callbacks, verbose=2)
        seconds = time.perf_counter() - start
        if not checkpoint.exists() or not np.isfinite(history.history["val_loss"]).all():
            raise RuntimeError(f"{name} training did not produce a valid checkpoint.")
        save_json(run_dir / f"{name}_history.json", history.history)
        save_history_plot(history.history, name, run_dir / f"{name}_learning_curves.png")
        del model
        tf.keras.backend.clear_session()
        gc.collect()
        model = tf.keras.models.load_model(str(checkpoint), compile=False)
        probabilities = model.predict(val_ds, verbose=0).reshape(-1)
        if not np.isfinite(probabilities).all():
            raise RuntimeError(f"{name} returned non-finite probabilities.")
        scores = calculate_metrics(parts["validation"]["y"], probabilities)
        results.append({"model": name, **scores, "training_seconds": seconds,
                        "epochs_run": len(history.history["loss"]),
                        "best_epoch_by_val_loss": int(np.argmin(history.history["val_loss"]) + 1),
                        "parameters": total_parameters,
                        "trainable_parameters": trainable_parameters})
        per_modality.extend(modality_metrics(parts["validation"], probabilities, name))
        predictions = parts["validation"][["path", "modality", "label", "y"]].copy()
        predictions["tumor_probability"] = probabilities
        predictions["predicted_y"] = (probabilities >= 0.5).astype(int)
        predictions.to_csv(run_dir / f"{name}_validation_predictions.csv", index=False)
        # Save after EACH model so progress is retained if a later model fails.
        pd.DataFrame(results).to_csv(run_dir / "validation_comparison.csv", index=False)
        pd.DataFrame(per_modality).to_csv(run_dir / "validation_by_modality.csv", index=False)
        del model
        gc.collect()
    # Never sort rounded values; tumour recall and speed break exact macro-F1 ties.
    comparison = pd.DataFrame(results).sort_values(
        ["macro_f1", "tumor_recall", "training_seconds"],
        ascending=[False, False, True]).reset_index(drop=True)
    comparison.to_csv(run_dir / "validation_comparison.csv", index=False)
    save_comparison_plot(comparison, run_dir / "validation_comparison.png")
    best_name = str(comparison.loc[0, "model"])
    save_json(run_dir / "selection.json", {
        "selected_model": best_name,
        "selection_rule": "Highest validation macro-F1; exact ties: tumor recall then faster fitting.",
        "checkpoint_rule": "Lowest validation loss within each model's training run.",
        "decision_threshold": 0.5,
        "test_used_for_selection": False,
    })
    print("\nVALIDATION COMPARISON (not test results):\n", comparison.round(4).to_string(index=False))
    print("\nSelected model:", best_name)
    return best_name


# ============================================================================
# PART 10 — Final evaluation of the already-selected model
# Do not change the model, threshold or training settings based on these scores.
# ============================================================================
def evaluate_selected_model(best_name, test_frame, args, run_dir):
    from sklearn.metrics import (classification_report, ConfusionMatrixDisplay,
                                 confusion_matrix, RocCurveDisplay)
    tf.keras.backend.clear_session()
    gc.collect()
    model = tf.keras.models.load_model(str(run_dir / "models" / f"{best_name}.keras"), compile=False)
    probabilities = model.predict(make_dataset(test_frame, args), verbose=0).reshape(-1)
    if not np.isfinite(probabilities).all():
        raise RuntimeError("Selected model returned non-finite test probabilities.")
    predicted = (probabilities >= 0.5).astype(int)
    y_true = test_frame["y"].to_numpy()
    scores = {"model": best_name, "split": "test", **calculate_metrics(y_true, probabilities)}
    save_json(run_dir / "selected_model_test_metrics.json", scores)
    pd.DataFrame([scores]).to_csv(run_dir / "selected_model_test_metrics.csv", index=False)
    pd.DataFrame(modality_metrics(test_frame, probabilities, best_name)).to_csv(
        run_dir / "selected_model_test_by_modality.csv", index=False)
    report = classification_report(y_true, predicted, labels=[0, 1],
                                   target_names=CLASS_NAMES, zero_division=0)
    (run_dir / "selected_model_test_report.txt").write_text(report, encoding="utf-8")
    predictions = test_frame[["source_path", "path", "modality", "label", "y"]].copy()
    predictions["tumor_probability"] = probabilities
    predictions["predicted_y"] = predicted
    predictions["predicted_label"] = np.where(predicted == 1, "tumor", "healthy")
    predictions.to_csv(run_dir / "selected_model_test_predictions.csv", index=False)
    matrix = confusion_matrix(y_true, predicted, labels=[0, 1])
    pd.DataFrame(matrix, index=["actual_healthy", "actual_tumor"],
                 columns=["predicted_healthy", "predicted_tumor"]).to_csv(
                     run_dir / "selected_model_test_confusion_matrix.csv")
    fig, axis = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES).plot(
        ax=axis, colorbar=False, cmap="Blues", values_format="d")
    axis.set_title(f"Held-out test: {best_name}")
    fig.tight_layout()
    fig.savefig(run_dir / "selected_model_test_confusion_matrix.png", dpi=160)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_true, probabilities, name=best_name, ax=axis)
    axis.plot([0, 1], [0, 1], "--", color="gray")
    axis.set_title("Selected model: held-out test ROC")
    fig.tight_layout()
    fig.savefig(run_dir / "selected_model_test_roc.png", dpi=160)
    plt.close(fig)
    # This is the exact validation-selected checkpoint; no test-set fitting.
    shutil.copy2(run_dir / "models" / f"{best_name}.keras", run_dir / "best_model.keras")
    save_json(run_dir / "model_metadata.json", {
        "model": best_name, "class_names": CLASS_NAMES, "positive_class": "tumor",
        "threshold": 0.5, "image_size": args.image_size,
        "input": "RGB float32 [0,255], resized with padding; scaling embedded in model",
        "training_modalities": ["CT", "MRI"], "paired_modalities": False,
        "patient_level_split_verified": False,
    })
    print("\nFINAL HELD-OUT TEST RESULTS (selected model only):\n", report)
    print(pd.DataFrame([scores]).round(4).to_string(index=False))


# ============================================================================
# PART 11 — Main: run the complete workflow in the correct order
# New timestamped output directory prevents mixing runs or stale checkpoints.
# ============================================================================
def main():
    args = parse_args()
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    load_dependencies()
    tf.keras.utils.set_random_seed(args.seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except (AttributeError, RuntimeError):
        pass
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass
    print("TensorFlow:", tf.__version__, "| GPU devices:", gpus)
    if not gpus and not args.split_only:
        print("WARNING: no GPU found. Training may be slow; enable a Colab GPU.")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    run_dir = (args.output_dir.expanduser().resolve() / timestamp)
    run_dir.mkdir(parents=True, exist_ok=False)
    config = vars(args).copy()
    config.update({"dataset": DATASET, "models": MODEL_NAMES,
                   "tensorflow_version": tf.__version__, "python_version": platform.python_version(),
                   "numpy_version": np.__version__, "pandas_version": pd.__version__,
                   "gpu_devices": [device.name for device in gpus],
                   "split_fractions": {"train": 0.70, "validation": 0.15, "test": 0.15},
                   "warning": "Image-level split; patient independence not verified."})
    save_json(run_dir / "run_config.json", config)
    print("\nAll outputs will be saved to:", run_dir)
    folders = locate_modalities(args)
    frame = inventory_images(folders, run_dir)
    frame = write_split_images(assign_splits(frame, args.seed), run_dir)
    if args.split_only:
        print("\nSplit-only run complete. No models trained.")
        return
    parts = {split: frame[frame["split"] == split].reset_index(drop=True)
             for split in ("train", "validation", "test")}
    best_name = train_and_compare(parts, args, run_dir)
    evaluate_selected_model(best_name, parts["test"], args, run_dir)
    print("\nFINISHED. Output folder:", run_dir)
    print("For your demo: validation_comparison.csv / .png, learning curves,")
    print("selected_model_test_confusion_matrix.png, test metrics, best_model.keras.")
    print("Research demonstration only: not a clinical diagnostic system.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted; completed files remain in the output folder.", file=sys.stderr)
        sys.exit(130)
