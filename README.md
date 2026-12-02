# MSc Brain Imaging Classifier

This MSc Data Science and Analytics project compares deep learning models for classifying individual brain CT and MRI images into two dataset labels: **healthy** and **tumour**.

## 1. Project aim

The project compares a small convolutional neural network, **SimpleCNN**, with two transfer-learning models, **MobileNetV2** and **ResNet50**. It asks whether a larger model delivers enough improvement in classification performance to justify its longer training time.

CT and MRI images are pooled as individual samples. The workflow does not combine paired CT and MRI scans from the same patient.

## 2. Dataset and methodology

The project uses the [Brain Tumor Multimodal Image (CT & MRI) dataset](https://www.kaggle.com/datasets/murtozalikhon/brain-tumor-multimodal-image-ct-and-mri).

| Modality | Healthy | Tumour | Total |
| --- | ---: | ---: | ---: |
| CT | 2,300 | 2,318 | 4,618 |
| MRI | 2,000 | 3,000 | 5,000 |
| **Total** | **4,300** | **5,318** | **9,618** |

The audit found **9,106 unique file hashes** across the 9,618 images. Byte-identical files were kept in the same partition. The recorded run used **6,757 training**, **1,440 validation**, and **1,421 test** images. The models were compared on the validation split, and the model with the highest validation macro-F1 was selected for test evaluation.

## 3. Interim results

| Model | Validation macro-F1 | Validation tumour recall | Recorded training time |
| --- | ---: | ---: | ---: |
| SimpleCNN | 0.8578 | 89.51% | 4 min 22 s |
| MobileNetV2 | 0.9592 | **96.63%** | 17 min 51 s |
| ResNet50 | **0.9621** | 95.76% | 51 min 19 s |

**ResNet50** achieved the highest validation macro-F1. On the internal test split, it recorded **96.90% accuracy**, **96.10% tumour recall**, and **0.9687 macro-F1**. It predicted healthy for 31 of the 794 tumour-labelled test images.

MobileNetV2 achieved higher validation tumour recall and had a shorter recorded training time. The models ran for different numbers of epochs, so the recorded durations describe this experiment.

These figures come from the run documented in the Interim Progress Report. The saved configuration, split manifest, and checkpoint are needed to reproduce the exact run.

![ResNet50 confusion matrix showing 614 true negatives, 13 false positives, 31 false negatives and 763 true positives](results/resnet50-test-confusion-matrix.png)

## 4. Set up and run in VS Code

These commands are for the project once `brain_tumor_pipeline.py` has been added. Open the project folder in VS Code, select **Terminal → New Terminal**, and run the following in PowerShell with Python 3.11 installed.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Download and extract the dataset. Replace the example path below with your extracted dataset folder. Run the audit and split first:

```powershell
.\.venv\Scripts\python.exe brain_tumor_pipeline.py --data-dir "D:\path\to\Dataset" --split-only
```

Run the same command without `--split-only` to train and evaluate the models. The pipeline saves its outputs in a timestamped folder under `brain_tumor_runs/`.

## 5. Follow project progress

- `main` holds the project overview and code ready for review.
- Commit changes from VS Code as the work progresses. Use GitHub releases to identify submitted versions once they are ready.

## 6. Limitations and next steps

The evaluation uses an internal image-level split. Patient independence has not been verified, and file hashing cannot detect related slices or re-encoded copies. The next steps are to report CT and MRI performance separately, review classification errors, and repeat the comparison to assess how stable the model ranking is.

This is an academic research project. The classifier has not been validated for clinical use.