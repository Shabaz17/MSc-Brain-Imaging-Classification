"""
Brain Tumour Classifier - complete single-file GUI (Streamlit).
Start it either way:
  python -m streamlit run app.py      (recommended)
  python app.py                       (this file relaunches itself through Streamlit)
"""
import os
import subprocess
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def _running_in_streamlit():
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except Exception:
        return False


if __name__ == "__main__" and not _running_in_streamlit():
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", os.path.abspath(__file__)])
    except KeyboardInterrupt:
        pass
    sys.exit(0)

import base64
import hashlib
import io
import time
import uuid
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="Brain Tumour Classifier", page_icon="🧠", layout="wide")

# =====================================================================
# 1. CONFIG - confirm RUN_DIR is the run that matches your reported results
# =====================================================================
RUN_DIR = Path(r"D:\MSc Project\brain_tumor_runs\20261105_001054_076405")
MODEL_FILES = {
    "ResNet50 (selected)": RUN_DIR / "best_model.keras",
    "MobileNetV2": RUN_DIR / "models" / "MobileNetV2.keras",
    "SimpleCNN": RUN_DIR / "models" / "SimpleCNN.keras",
}
MODELS = {k: str(v) for k, v in MODEL_FILES.items() if v.exists()}
IMG_SIZE = (224, 224)  # models take raw RGB 0-255; preprocessing is inside the model
IMG_TYPES = ["jpg", "jpeg", "png", "bmp"]

# Recorded results from the project's own training and test output screenshots.
TEST_METRICS = [("Accuracy", "96.90%", 0.969), ("Tumour recall", "96.10%", 0.961),
                ("Tumour precision", "98.32%", 0.9832), ("Specificity", "97.93%", 0.9793),
                ("Macro-F1", "0.9687", 0.9687), ("ROC-AUC", "0.9935", 0.9935)]
VAL_ROWS = [("ResNet50", 0.9621, "3,079 s", "23.9M"), ("MobileNetV2", 0.9592, "1,071 s", "2.4M"),
            ("SimpleCNN", 0.8578, "262 s", "0.11M")]
TN, FP, FN, TP = 614, 13, 31, 763

# =====================================================================
# 2. STYLE (CSS: theme, animations)
# =====================================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root{--bg:#070b1a;--cyan:#22d3ee;--violet:#8b5cf6;--good:#2ee6a6;--bad:#ff4d6d;--warn:#ffb547;--text:#e6ecff;--muted:#8fa0c8;}
html,body,[class*="css"],.stApp{font-family:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif;color:var(--text);}
.stApp{background:radial-gradient(1100px 600px at 8% -10%,rgba(139,92,246,.28),transparent 60%),radial-gradient(900px 520px at 100% 0%,rgba(34,211,238,.20),transparent 55%),radial-gradient(800px 600px at 50% 120%,rgba(46,230,166,.10),transparent 60%),var(--bg);overflow-x:hidden;}
.stApp::before,.stApp::after{content:"";position:fixed;width:46vw;height:46vw;border-radius:50%;filter:blur(90px);opacity:.30;pointer-events:none;z-index:0;}
.stApp::before{background:#8b5cf6;top:-18vw;left:-12vw;animation:float1 18s ease-in-out infinite;}
.stApp::after{background:#22d3ee;bottom:-22vw;right:-14vw;animation:float2 22s ease-in-out infinite;}
[data-testid="stAppViewContainer"],[data-testid="stSidebar"]{position:relative;z-index:1;}
[data-testid="stHeader"]{background:transparent;}
#MainMenu,footer{visibility:hidden;}
.block-container{padding-top:1.4rem;max-width:1250px;}
@keyframes float1{0%,100%{transform:translate(0,0) scale(1)}50%{transform:translate(8vw,6vw) scale(1.12)}}
@keyframes float2{0%,100%{transform:translate(0,0) scale(1)}50%{transform:translate(-7vw,-5vw) scale(1.1)}}
@keyframes rise{from{opacity:0;transform:translateY(22px) scale(.985)}to{opacity:1;transform:none}}
@keyframes shift{0%{background-position:0% 50%}100%{background-position:200% 50%}}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(46,230,166,.6)}70%{box-shadow:0 0 0 10px rgba(46,230,166,0)}100%{box-shadow:0 0 0 0 rgba(46,230,166,0)}}
@keyframes ringfill{from{stroke-dashoffset:326.73}to{stroke-dashoffset:var(--target)}}
@keyframes barfill{from{width:0}to{width:var(--w)}}
@keyframes scan{0%{top:-4%}50%{top:100%}100%{top:-4%}}
@keyframes scanonce{0%{top:-4%;opacity:1}90%{top:100%;opacity:1}100%{top:100%;opacity:0}}
@keyframes dots{0%{content:'.'}33%{content:'..'}66%{content:'...'}100%{content:'.'}}
@keyframes borderglow{0%,100%{border-color:rgba(34,211,238,.35)}50%{border-color:rgba(139,92,246,.75)}}
@keyframes pop{0%{transform:scale(.7);opacity:0}70%{transform:scale(1.06)}100%{transform:scale(1);opacity:1}}
.hero{padding:10px 4px 18px 4px;animation:rise .8s cubic-bezier(.2,.8,.2,1) both;}
.badge{display:inline-flex;align-items:center;gap:8px;padding:6px 14px;border-radius:999px;background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.10);font-size:.78rem;color:var(--muted);letter-spacing:.04em;}
.dot{width:9px;height:9px;border-radius:50%;background:var(--good);animation:pulse 2s infinite;}
.title{font-size:3rem;font-weight:800;line-height:1.08;margin:12px 0 4px 0;background:linear-gradient(90deg,#22d3ee,#8b5cf6,#2ee6a6,#22d3ee);background-size:200% auto;-webkit-background-clip:text;background-clip:text;color:transparent;animation:shift 9s linear infinite;}
.subtitle{color:var(--muted);font-size:1.05rem;margin:0;}
.notice{margin:14px 0 18px 0;padding:12px 16px;border-radius:14px;background:linear-gradient(90deg,rgba(255,181,71,.14),rgba(255,77,109,.10));border:1px solid rgba(255,181,71,.35);color:#ffe2b0;font-size:.88rem;animation:rise .9s .1s both;}
.card{position:relative;background:linear-gradient(160deg,rgba(255,255,255,.065),rgba(255,255,255,.025));border:1px solid rgba(255,255,255,.09);border-radius:22px;padding:20px 22px;backdrop-filter:blur(16px);box-shadow:0 14px 44px rgba(0,0,0,.40);animation:rise .7s cubic-bezier(.2,.8,.2,1) both;transition:transform .35s cubic-bezier(.2,.8,.2,1),border-color .35s,box-shadow .35s;margin-bottom:14px;}
.card:hover{transform:translateY(-4px);border-color:rgba(34,211,238,.45);box-shadow:0 20px 56px rgba(34,211,238,.12),0 14px 44px rgba(0,0,0,.45);}
.eyebrow{font-size:.72rem;letter-spacing:.14em;text-transform:uppercase;color:var(--muted);margin-bottom:10px;font-weight:600;}
.muted{color:var(--muted);font-size:.86rem;line-height:1.5;margin:8px 0 0 0;}
.imgwrap{position:relative;border-radius:16px;overflow:hidden;line-height:0;background:#000;border:1px solid rgba(255,255,255,.10);}
.imgwrap img{width:100%;display:block;image-rendering:auto;}
.imgwrap::before,.imgwrap::after{content:"";position:absolute;width:26px;height:26px;border:2px solid var(--cyan);z-index:3;opacity:.9;}
.imgwrap::before{top:10px;left:10px;border-right:none;border-bottom:none;border-radius:8px 0 0 0;}
.imgwrap::after{bottom:10px;right:10px;border-left:none;border-top:none;border-radius:0 0 8px 0;}
.scanline{position:absolute;left:0;right:0;height:3px;z-index:2;background:linear-gradient(90deg,transparent,#22d3ee,transparent);box-shadow:0 0 22px 4px rgba(34,211,238,.8);animation:scanonce 2.2s ease-in-out both;}
.scanline.loop{animation:scan 1.6s ease-in-out infinite;}
.loading{display:flex;align-items:center;gap:10px;margin-top:14px;color:var(--cyan);font-weight:600;}
.loading span::after{content:'.';animation:dots 1.2s steps(1) infinite;}
.verdict-row{display:flex;align-items:center;gap:22px;flex-wrap:wrap;}
.ring{flex:0 0 auto;filter:drop-shadow(0 0 14px rgba(34,211,238,.25));}
.ring-bg{fill:none;stroke:rgba(255,255,255,.08);stroke-width:9;}
.ring-fg{fill:none;stroke-width:9;stroke-linecap:round;stroke-dasharray:326.73;stroke-dashoffset:326.73;transform:rotate(-90deg);transform-origin:50% 50%;transform-box:fill-box;animation:ringfill 1.5s cubic-bezier(.2,.8,.2,1) .15s forwards;}
.ring-num{font:800 25px 'Inter',sans-serif;fill:#fff;text-anchor:middle;}
.ring-sub{font:500 8.5px 'Inter',sans-serif;fill:#8fa0c8;text-anchor:middle;letter-spacing:.08em;text-transform:uppercase;}
.vlabel{font-size:2.3rem;font-weight:800;line-height:1.1;background:linear-gradient(90deg,var(--c1),var(--c2));-webkit-background-clip:text;background-clip:text;color:transparent;animation:pop .6s .2s both;}
.chips{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px;}
.chip{padding:5px 12px;border-radius:999px;font-size:.76rem;font-weight:700;letter-spacing:.03em;animation:pop .5s .4s both;border:1px solid transparent;}
.chip.good{background:rgba(46,230,166,.13);color:#2ee6a6;border-color:rgba(46,230,166,.4);}
.chip.bad{background:rgba(255,77,109,.14);color:#ff7a92;border-color:rgba(255,77,109,.45);}
.chip.warn{background:rgba(255,181,71,.14);color:#ffc977;border-color:rgba(255,181,71,.45);}
.chip.info{background:rgba(139,92,246,.16);color:#c3adff;border-color:rgba(139,92,246,.45);}
.chip.cyan{background:rgba(34,211,238,.12);color:#67e8f9;border-color:rgba(34,211,238,.4);}
.bar{position:relative;height:12px;border-radius:999px;background:rgba(255,255,255,.07);margin-top:22px;overflow:visible;}
.bar-fill{height:100%;border-radius:999px;background:linear-gradient(90deg,#22d3ee,#8b5cf6);animation:barfill 1.3s cubic-bezier(.2,.8,.2,1) .2s both;box-shadow:0 0 16px rgba(139,92,246,.55);}
.tick{position:absolute;top:-6px;width:2px;height:24px;background:#fff;border-radius:2px;box-shadow:0 0 8px #fff;}
.band{position:absolute;top:0;height:100%;background:rgba(255,181,71,.22);border-left:1px dashed rgba(255,181,71,.7);border-right:1px dashed rgba(255,181,71,.7);}
.bar-legend{display:flex;justify-content:space-between;font-size:.72rem;color:var(--muted);margin-top:8px;}
.grid{display:grid;gap:14px;margin-bottom:14px;}
.g3{grid-template-columns:repeat(3,minmax(0,1fr));}
.g2{grid-template-columns:repeat(2,minmax(0,1fr));}
@media(max-width:900px){.g3{grid-template-columns:repeat(2,minmax(0,1fr));}}
.tile{padding:18px;border-radius:20px;background:linear-gradient(160deg,rgba(255,255,255,.07),rgba(255,255,255,.02));border:1px solid rgba(255,255,255,.09);animation:rise .7s both;transition:transform .3s,border-color .3s;}
.tile:hover{transform:translateY(-4px) scale(1.01);border-color:rgba(139,92,246,.6);}
.tile .k{font-size:.72rem;letter-spacing:.12em;text-transform:uppercase;color:var(--muted);font-weight:600;}
.tile .v{font-size:2rem;font-weight:800;margin:6px 0 10px 0;color:#fff;}
.mini{height:6px;border-radius:99px;background:rgba(255,255,255,.08);overflow:hidden;}
.mini>i{display:block;height:100%;border-radius:99px;background:linear-gradient(90deg,var(--cyan),var(--violet));animation:barfill 1.3s cubic-bezier(.2,.8,.2,1) .2s both;}
.cm{display:grid;grid-template-columns:110px 1fr 1fr;gap:8px;align-items:stretch;}
.cmh{font-size:.72rem;color:var(--muted);display:flex;align-items:center;justify-content:center;text-align:center;letter-spacing:.06em;text-transform:uppercase;}
.cmc{border-radius:14px;padding:22px 8px;text-align:center;font-size:1.9rem;font-weight:800;animation:pop .6s both;}
.cmc small{display:block;font-size:.7rem;font-weight:500;opacity:.8;margin-top:2px;}
.cmc.ok{background:rgba(46,230,166,calc(.10 + var(--a) * .38));border:1px solid rgba(46,230,166,.4);}
.cmc.no{background:rgba(255,77,109,calc(.10 + var(--a) * 2.5));border:1px solid rgba(255,77,109,.45);}
.mrow{display:grid;grid-template-columns:150px 1fr 90px 110px;gap:14px;align-items:center;padding:10px 0;border-bottom:1px solid rgba(255,255,255,.06);font-size:.88rem;}
.mrow:last-child{border-bottom:none;}
.mrow .nm{font-weight:700;}
.flow{display:flex;flex-wrap:wrap;gap:10px;align-items:center;}
.step{padding:10px 16px;border-radius:14px;background:rgba(34,211,238,.08);border:1px solid rgba(34,211,238,.3);font-size:.85rem;font-weight:600;animation:rise .6s both;}
.arrow{color:var(--muted);}
.stTabs [data-baseweb="tab-list"]{gap:6px;background:rgba(255,255,255,.04);padding:6px;border-radius:16px;border:1px solid rgba(255,255,255,.07);}
.stTabs [data-baseweb="tab"]{border-radius:11px;padding:9px 20px;color:#9fb0d9;font-weight:600;transition:all .25s;}
.stTabs [data-baseweb="tab"]:hover{color:#fff;background:rgba(255,255,255,.05);}
.stTabs [aria-selected="true"]{background:linear-gradient(135deg,rgba(34,211,238,.25),rgba(139,92,246,.30));color:#fff;}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"]{display:none;}
[data-testid="stFileUploaderDropzone"]{background:rgba(255,255,255,.03);border:1.5px dashed rgba(34,211,238,.5);border-radius:20px;padding:26px;transition:all .3s;animation:borderglow 4s ease-in-out infinite;}
[data-testid="stFileUploaderDropzone"]:hover{background:rgba(34,211,238,.07);box-shadow:0 0 36px rgba(34,211,238,.18);}
[data-testid="stSidebar"]{background:rgba(9,14,34,.86);border-right:1px solid rgba(255,255,255,.07);backdrop-filter:blur(14px);}
.stDownloadButton button,.stButton button{background:linear-gradient(135deg,#22d3ee,#8b5cf6);color:#06101f;border:0;border-radius:12px;font-weight:700;padding:.55rem 1.2rem;transition:transform .2s,box-shadow .2s;}
.stDownloadButton button:hover,.stButton button:hover{transform:translateY(-2px) scale(1.02);box-shadow:0 10px 28px rgba(139,92,246,.45);color:#06101f;}
[data-testid="stProgress"]>div>div>div>div{background:linear-gradient(90deg,#22d3ee,#8b5cf6);}
[data-testid="stDataFrame"]{border-radius:16px;overflow:hidden;border:1px solid rgba(255,255,255,.08);}
.foot{text-align:center;color:var(--muted);font-size:.78rem;margin:26px 0 8px 0;}
@media (prefers-reduced-motion:reduce){*{animation-duration:.01ms!important;animation-iteration-count:1!important;transition:none!important;}}
</style>
"""


# =====================================================================
# 3. HTML COMPONENTS
# =====================================================================
def H(s):
    """Strip indentation and blank lines so Markdown never treats the HTML as a code block."""
    return "\n".join(line.strip() for line in s.splitlines() if line.strip())


def show(html):
    st.markdown(H(html), unsafe_allow_html=True)


def b64(img):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def hero(model_name):
    return f"""
    <div class="hero">
    <span class="badge"><span class="dot"></span>Model online &middot; {model_name} &middot; runs locally</span>
    <div class="title">Brain Tumour Classifier</div>
    <p class="subtitle">Deep-learning analysis of CT and MRI images &middot; research prototype</p>
    </div>
    <div class="notice"><b>Research prototype &mdash; not for diagnosis or patient management.</b>
    Output shows agreement with dataset labels only. Images are processed on this computer and are not uploaded.</div>
    """


def ring(p, c1, c2):
    circ = 2 * 3.14159265 * 52
    off = circ * (1 - min(max(p, 0.0), 1.0))
    uid = uuid.uuid4().hex[:6]
    return f"""
    <svg class="ring" viewBox="0 0 120 120" width="180" height="180">
    <defs><linearGradient id="g{uid}" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{c1}"/><stop offset="1" stop-color="{c2}"/></linearGradient></defs>
    <circle class="ring-bg" cx="60" cy="60" r="52"/>
    <circle class="ring-fg" cx="60" cy="60" r="52" stroke="url(#g{uid})" style="--target:{off:.2f}"/>
    <text class="ring-num" x="60" y="62">{p * 100:.1f}%</text>
    <text class="ring-sub" x="60" y="78">tumour score</text>
    </svg>
    """


def image_card(img, title, loop=False):
    cls = "scanline loop" if loop else "scanline"
    return f"""
    <div class="card"><div class="eyebrow">{title}</div>
    <div class="imgwrap"><img src="data:image/png;base64,{b64(img)}"/><div class="{cls}"></div></div></div>
    """


def verdict_card(p, thr, band, review, dup):
    tumour = p >= thr
    label = "Tumour" if tumour else "Healthy"
    c1, c2 = ("#ff4d6d", "#ff9a4c") if tumour else ("#2ee6a6", "#22d3ee")
    chip_cls = "bad" if tumour else "good"
    chips = f'<span class="chip {chip_cls}">{label.upper()}</span>'
    chips += '<span class="chip cyan">Binary classifier</span>'
    if review:
        chips += '<span class="chip warn">Needs review</span>'
    if dup:
        chips += f'<span class="chip info">Exact copy of {dup} image</span>'
    lo = max(thr - band, 0.0) * 100
    wd = (min(thr + band, 1.0) - max(thr - band, 0.0)) * 100
    if review:
        note = "The score is close to the decision threshold, so this result is uncertain."
    else:
        note = "Score is clearly on one side of the decision threshold."
    return f"""
    <div class="card"><div class="eyebrow">Model output</div>
    <div class="verdict-row">{ring(p, c1, c2)}
    <div><div class="vlabel" style="--c1:{c1};--c2:{c2}">{label}</div>
    <div class="chips">{chips}</div><p class="muted">{note}</p></div></div>
    <div class="bar"><div class="band" style="left:{lo:.1f}%;width:{wd:.1f}%"></div>
    <div class="bar-fill" style="--w:{p * 100:.1f}%"></div>
    <div class="tick" style="left:{thr * 100:.1f}%"></div></div>
    <div class="bar-legend"><span>0.0</span><span>threshold {thr:.2f} (shaded = review band)</span><span>1.0</span></div></div>
    """


def compare_cards(rows, thr):
    cards = ""
    for i, (name, p) in enumerate(rows):
        tumour = p >= thr
        cls = "bad" if tumour else "good"
        word = "TUMOUR" if tumour else "HEALTHY"
        cards += f"""
        <div class="tile" style="animation-delay:{i * 0.12:.2f}s">
        <div class="k">{name}</div><div class="v">{p * 100:.1f}%</div>
        <div class="mini"><i style="--w:{p * 100:.1f}%"></i></div>
        <div class="chips"><span class="chip {cls}">{word}</span></div></div>
        """
    return f'<div class="grid g3">{cards}</div>'


def summary_tiles(items):
    cards = ""
    for i, (k, v, frac) in enumerate(items):
        cards += f"""
        <div class="tile" style="animation-delay:{i * 0.08:.2f}s"><div class="k">{k}</div>
        <div class="v">{v}</div><div class="mini"><i style="--w:{frac * 100:.1f}%"></i></div></div>
        """
    return f'<div class="grid g3">{cards}</div>'


def evidence_html():
    cm_html = f"""
    <div class="card"><div class="eyebrow">Held-out test confusion matrix &middot; 1,421 images</div>
    <div class="cm"><div></div><div class="cmh">Predicted healthy</div><div class="cmh">Predicted tumour</div>
    <div class="cmh">Actual healthy</div>
    <div class="cmc ok" style="--a:{TN / (TN + FP):.3f}">{TN}<small>correct</small></div>
    <div class="cmc no" style="--a:{FP / (TN + FP):.3f}">{FP}<small>false alarms</small></div>
    <div class="cmh">Actual tumour</div>
    <div class="cmc no" style="--a:{FN / (FN + TP):.3f}">{FN}<small>missed tumours</small></div>
    <div class="cmc ok" style="--a:{TP / (FN + TP):.3f}">{TP}<small>correct</small></div></div></div>
    """
    rows = ""
    for name, f1, secs, params in VAL_ROWS:
        sel = ""
        if name == "ResNet50":
            sel = ' <span class="chip good" style="margin-left:6px">selected</span>'
        rows += f"""
        <div class="mrow"><div class="nm">{name}{sel}</div>
        <div class="mini"><i style="--w:{f1 * 100:.1f}%"></i></div>
        <div>{f1:.4f}</div><div class="muted" style="margin:0">{secs} &middot; {params}</div></div>
        """
    val_html = f"""
    <div class="card"><div class="eyebrow">Validation comparison &middot; macro-F1, time, parameters</div>{rows}</div>
    """
    return cm_html, val_html


# =====================================================================
# 4. MODEL HELPERS
# =====================================================================
@st.cache_resource(show_spinner=False)
def load_model(path):
    return tf.keras.models.load_model(path, compile=False)


@st.cache_data(show_spinner=False)
def load_hashes():
    found = next(RUN_DIR.rglob("split_manifest.csv"), None) if RUN_DIR.exists() else None
    if found:
        df = pd.read_csv(found)
        if {"hash", "split"} <= set(df.columns):
            return dict(zip(df["hash"], df["split"]))
    return {}


def preprocess(img):
    arr = np.array(img.convert("RGB"), dtype="float32")
    x = tf.image.resize(arr, IMG_SIZE, method="bilinear").numpy()
    shown = Image.fromarray(np.clip(x, 0, 255).astype("uint8"))
    return shown, x[None]


def p_tumour(model, x):
    return float(np.asarray(model(x, training=False)).reshape(-1)[0])


def last_4d(m):
    for layer in reversed(m.layers):
        try:
            if len(layer.output.shape) == 4:
                return layer.name
        except Exception:
            pass
    return None


def gradcam(model, x):
    x = tf.convert_to_tensor(x)
    base = next((l for l in model.layers
                 if isinstance(l, tf.keras.Model) and not isinstance(l, tf.keras.Sequential)), None)
    with tf.GradientTape() as tape:
        if base is None:
            gm = tf.keras.Model(model.inputs, [model.get_layer(last_4d(model)).output, model.output])
            conv, preds = gm(x)
            loss = preds[:, 0]
        else:
            pre = tf.keras.Model(model.inputs, base.input)
            bm = tf.keras.Model(base.inputs, [base.get_layer(last_4d(base)).output, base.output])
            h = pre(x)
            conv, h = bm(h)
            for layer in model.layers[model.layers.index(base) + 1:]:
                h = layer(h)
            loss = h[:, 0]
    grads = tape.gradient(loss, conv)
    w = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv[0] * w, axis=-1))
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return cam.numpy()


def overlay(img, cam, alpha):
    cam_img = Image.fromarray(np.uint8(255 * cam)).resize(img.size, Image.BILINEAR)
    heat = (matplotlib.colormaps["jet"](np.array(cam_img) / 255.0)[:, :, :3] * 255).astype("uint8")
    return Image.blend(img.convert("RGB"), Image.fromarray(heat), alpha)


# =====================================================================
# 5. APP
# =====================================================================
st.markdown(CSS, unsafe_allow_html=True)

if not MODELS:
    st.error(f"No model files found in: {RUN_DIR}. Check RUN_DIR at the top of app.py.")
    st.stop()

with st.sidebar:
    st.markdown("### 🧠 Control panel")
    chosen = st.selectbox("Model", list(MODELS))
    thr = st.slider("Tumour decision threshold", min_value=0.05, max_value=0.95, value=0.50, step=0.05,
                    help="Lower values catch more tumour-labelled images but raise false alarms.")
    band = st.slider("'Needs review' band (+/-)", min_value=0.0, max_value=0.40, value=0.15, step=0.05)
    heat_alpha = st.slider("Heatmap strength", min_value=0.1, max_value=0.9, value=0.45, step=0.05)
    st.caption(f"{len(MODELS)} model(s) found in the run folder.")
    st.caption("Evidence tab numbers are recorded project results, not live calculations.")

try:
    model = load_model(MODELS[chosen])
except Exception as e:
    st.error(f"Could not load {chosen}: {e}")
    st.stop()

show(hero(chosen))
tab_a, tab_b, tab_c, tab_d = st.tabs(["Analyse image", "Batch folder", "Model evidence", "How it works"])

# ---------- Analyse ----------
with tab_a:
    up = st.file_uploader("Drop a CT or MRI image here", type=IMG_TYPES, key="single")
    if up is None:
        show("""<div class="card"><div class="eyebrow">Ready</div>
        <p class="muted" style="margin:0">Upload a brain CT or MRI image to see the model's tumour score, an
        uncertainty flag and an explanation heatmap. Move the threshold slider to see how decisions change.</p></div>""")
    else:
        try:
            raw = up.getvalue()
            img, x = preprocess(Image.open(io.BytesIO(raw)))
        except Exception as e:
            st.error(f"This file could not be read as an image: {e}")
            st.stop()
        holder = st.empty()
        holder.markdown(H(image_card(img, "Input image", loop=True) +
                          '<div class="loading"><span>Analysing image</span></div>'), unsafe_allow_html=True)
        time.sleep(0.9)  # short cosmetic pause so the scan animation is visible
        p = p_tumour(model, x)
        holder.empty()
        review = abs(p - thr) <= band
        dup = load_hashes().get(hashlib.sha256(raw).hexdigest())
        c1, c2 = st.columns([1, 1.25])
        with c1:
            show(image_card(img, "Input image (resized to 224 x 224)"))
        with c2:
            show(verdict_card(p, thr, band, review, dup))
        if st.toggle("Show explanation heatmap (Grad-CAM)", value=True):
            try:
                cam = gradcam(model, x)
                h1, h2 = st.columns(2)
                with h1:
                    show(image_card(img, "Original"))
                with h2:
                    show(image_card(overlay(img, cam, heat_alpha), "Regions influencing the tumour score"))
                st.caption("Warm colours mark regions with the strongest influence on the score. "
                           "This is an explanation aid, not proof that the model is looking at pathology.")
            except Exception as e:
                st.info(f"Heatmap unavailable for this model: {e}")
        if len(MODELS) > 1 and st.toggle("Compare all models on this image"):
            rows = []
            for n, path in MODELS.items():
                try:
                    rows.append((n, p_tumour(load_model(path), x)))
                except Exception:
                    pass
            show(compare_cards(rows, thr))

# ---------- Batch ----------
with tab_b:
    files = st.file_uploader("Select several images", type=IMG_TYPES, accept_multiple_files=True, key="batch")
    if files:
        prog = st.progress(0.0)
        rows = []
        for i, f in enumerate(files):
            try:
                _, xb = preprocess(Image.open(f))
                pb = p_tumour(model, xb)
                rows.append({"file": f.name, "model": chosen, "tumour_score": round(pb, 4),
                             "label": "tumour" if pb >= thr else "healthy",
                             "needs_review": abs(pb - thr) <= band})
            except Exception:
                rows.append({"file": f.name, "model": chosen, "tumour_score": None,
                             "label": "unreadable", "needs_review": None})
            prog.progress((i + 1) / len(files))
        out = pd.DataFrame(rows)
        n = len(out)
        nt = int((out["label"] == "tumour").sum())
        nh = int((out["label"] == "healthy").sum())
        nr = int((out["needs_review"] == True).sum())  # noqa: E712
        show(summary_tiles([("Images", str(n), 1.0), ("Tumour", str(nt), nt / max(n, 1)),
                            ("Healthy", str(nh), nh / max(n, 1))]))
        show(summary_tiles([("Needs review", str(nr), nr / max(n, 1))]))
        st.dataframe(out, hide_index=True, use_container_width=True)
        st.download_button("Download results (CSV)", out.to_csv(index=False), "predictions.csv", "text/csv")
    else:
        show("""<div class="card"><div class="eyebrow">Batch mode</div>
        <p class="muted" style="margin:0">Select multiple images to classify them together and export a CSV with
        the label, score and review flag for every file.</p></div>""")

# ---------- Evidence ----------
with tab_c:
    show('<div class="eyebrow" style="margin-top:6px">ResNet50 &middot; held-out test results (1,421 images)</div>')
    show(summary_tiles(TEST_METRICS))
    cm_html, val_html = evidence_html()
    e1, e2 = st.columns(2)
    with e1:
        show(cm_html)
    with e2:
        show(val_html)
    show("""<div class="card"><div class="eyebrow">Read these results carefully</div>
    <p class="muted" style="margin:0">These are internal, image-level results on one dataset split. Patient-level
    separation is not verified, near-duplicate images may exist, and each model was trained once. The 31 missed
    tumour-labelled images show why accuracy alone is not enough.</p></div>""")

# ---------- How it works ----------
with tab_d:
    steps = ["Upload image", "Convert to RGB", "Resize to 224 x 224", "ResNet50 (preprocessing built in)",
             "Tumour score 0-1", "Threshold + review band"]
    flow = '<span class="arrow">&rarr;</span>'.join(
        f'<span class="step" style="animation-delay:{i * 0.12:.2f}s">{s}</span>' for i, s in enumerate(steps))
    show(f'<div class="card"><div class="eyebrow">Prediction pipeline</div><div class="flow">{flow}</div></div>')
    show("""<div class="grid g2">
    <div class="card"><div class="eyebrow">What the GUI offers</div>
    <p class="muted" style="margin:0">Single-image analysis, an adjustable decision threshold, an uncertainty band,
    Grad-CAM explanation, side-by-side model comparison, batch CSV export, an exact-copy check against the dataset
    split and the project's recorded evidence.</p></div>
    <div class="card"><div class="eyebrow">Limits</div>
    <p class="muted" style="margin:0">Binary classification of dataset labels only. No localisation or tumour
    typing, no clinical validation, no verified patient-level separation. Not for diagnosis or patient
    management.</p></div></div>""")

show('<div class="foot">Brain Tumour Classifier &middot; MSc research prototype &middot; processed locally</div>')

# END OF FILE app.py