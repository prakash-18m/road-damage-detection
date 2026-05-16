"""
RoadScan AI — Image Detection & Full Analysis
Detects: Longitudinal Crack (0), Transverse Crack (1), Alligator Crack (2), Potholes (3)
Model: YOLOv8_Small_RDD.pt trained on CRDDC2022 Japan + India dataset
"""

import logging
from pathlib import Path
from collections import defaultdict
from datetime import datetime
import io
import json
import time

import cv2
import numpy as np
import streamlit as st
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image
from ultralytics import YOLO

from sample_utils.download import download_file

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RoadScan AI — Image Analysis",
    page_icon="📷",
    layout="wide",
    initial_sidebar_state="expanded",
)

HERE             = Path(__file__).parent
ROOT             = HERE.parent
MODEL_URL        = "https://github.com/oracl4/RoadDamageDetection/raw/main/models/YOLOv8_Small_RDD.pt"
MODEL_LOCAL_PATH = ROOT / "models" / "YOLOv8_Small_RDD.pt"
logger           = logging.getLogger(__name__)

# ════════════════════════════════════════════════════════════════════════════
# CSS — consistent with Home.py "Tactical Grid" theme
# ════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=DM+Mono:ital,wght@0,300;0,400;0,500;1,300&family=Barlow:wght@300;400;500;600;700;800;900&display=swap');

:root {
  --ink:    #060910; --ink1:  #0c1221; --ink2:  #111827;
  --ink3:   #1a2540; --wire:  #1e304d; --wire2: #253660;
  --neon:   #00c8f0; --neon2: #00f0b4;
  --warn:   #f59e0b; --danger:#ef4444; --ok:    #22c55e;
  --txt0:   #f0f6ff; --txt1:  #9db8d8; --txt2:  #4a6080; --txt3:  #2a3d58;
  --ff-h:  'Bebas Neue',sans-serif;
  --ff-b:  'Barlow',sans-serif;
  --ff-m:  'DM Mono',monospace;
}
html,body,[class*="css"]{font-family:var(--ff-b)!important;background:var(--ink)!important;color:var(--txt0)!important;}
.stApp{background:var(--ink)!important;}
#MainMenu,footer,header{visibility:hidden;}
.stApp::before{content:'';position:fixed;inset:0;background:repeating-linear-gradient(0deg,transparent,transparent 2px,rgba(0,200,240,.01) 2px,rgba(0,200,240,.01) 4px);pointer-events:none;z-index:9999;}
section[data-testid="stSidebar"]{background:var(--ink1)!important;border-right:1px solid var(--wire)!important;}
section[data-testid="stSidebar"] .stMarkdown{color:var(--txt1);}

/* PAGE HEADER */
.pg-header{background:var(--ink1);border:1px solid var(--wire);border-top:3px solid var(--neon);padding:1.8rem 2.4rem;margin-bottom:1.5rem;position:relative;overflow:hidden;}
.pg-header::after{content:'IMG';position:absolute;right:1.5rem;bottom:-1rem;font-family:var(--ff-h);font-size:6rem;color:rgba(0,200,240,.04);pointer-events:none;}
.pg-header h1{font-family:var(--ff-h);font-size:2.2rem;letter-spacing:.06em;margin:0 0 .2rem;color:var(--txt0);}
.pg-header p{font-family:var(--ff-m);font-size:.7rem;color:var(--txt2);letter-spacing:.14em;margin:0;}

/* SECTION DIVIDER */
.sec{display:flex;align-items:center;gap:.9rem;margin:2rem 0 1rem;font-family:var(--ff-m);font-size:.66rem;letter-spacing:.22em;color:var(--txt3);text-transform:uppercase;}
.sec::before{content:'';width:3px;height:13px;background:var(--neon);flex-shrink:0;}
.sec::after{content:'';flex:1;height:1px;background:var(--wire);}

/* KPI ROW */
.kpi-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:1px;background:var(--wire);border:1px solid var(--wire);margin:1.2rem 0 1.8rem;}
.kpi{background:var(--ink1);padding:1.2rem 1.3rem;position:relative;overflow:hidden;}
.kpi::after{content:'';position:absolute;bottom:0;right:0;width:50px;height:50px;background:radial-gradient(circle at br,rgba(0,200,240,.05),transparent);}
.kpi.red::after{background:radial-gradient(circle at br,rgba(239,68,68,.06),transparent);}
.kpi.amber::after{background:radial-gradient(circle at br,rgba(245,158,11,.06),transparent);}
.kpi.green::after{background:radial-gradient(circle at br,rgba(34,197,94,.06),transparent);}
.kpi .lbl{font-family:var(--ff-m);font-size:.6rem;letter-spacing:.18em;color:var(--txt3);text-transform:uppercase;}
.kpi .val{font-family:var(--ff-h);font-size:2.2rem;letter-spacing:.04em;line-height:1.1;margin:.1rem 0;}
.kpi .sub{font-size:.76rem;color:var(--txt2);}
.kpi.neon .val{color:var(--neon);}
.kpi.red .val{color:var(--danger);}
.kpi.amber .val{color:var(--warn);}
.kpi.green .val{color:var(--ok);}

/* DAMAGE ROW */
.dmg-row{display:flex;align-items:center;gap:.7rem;background:var(--ink1);border:1px solid var(--wire);border-bottom:none;padding:.6rem 1.1rem;font-family:var(--ff-m);font-size:.78rem;}
.dmg-row:last-of-type{border-bottom:1px solid var(--wire);}
.dot{width:8px;height:8px;border-radius:50%;flex-shrink:0;}
.dmg-label{flex:1;color:var(--txt0);letter-spacing:.04em;}
.dmg-conf{color:var(--txt3);font-size:.7rem;min-width:60px;text-align:right;}
.dmg-badge{font-family:var(--ff-m);font-size:.72rem;font-weight:500;padding:2px 10px;min-width:30px;text-align:center;letter-spacing:.04em;}
.prog-track{height:3px;background:var(--ink3);margin-bottom:.3rem;}
.prog-bar{height:3px;}

/* SEVERITY PANEL */
.sev-panel{background:var(--ink1);border:1px solid var(--wire);padding:1.5rem 1.6rem;}
.sev-eyebrow{font-family:var(--ff-m);font-size:.6rem;letter-spacing:.2em;color:var(--txt3);text-transform:uppercase;margin-bottom:.4rem;}
.sev-big{font-family:var(--ff-h);font-size:3rem;letter-spacing:.06em;line-height:1;}
.sev-big.LOW{color:var(--ok);}
.sev-big.MEDIUM{color:var(--warn);}
.sev-big.HIGH{color:var(--danger);}
hr.sev-hr{border:none;border-top:1px solid var(--wire);margin:1rem 0;}
.sev-table{width:100%;font-family:var(--ff-m);font-size:.74rem;border-collapse:collapse;}
.sev-table td{padding:.32rem 0;vertical-align:top;}
.sev-table td:first-child{color:var(--txt2);width:50%;}
.sev-table td:last-child{font-weight:500;}

/* BUTTONS */
.stDownloadButton>button,.stButton>button{background:var(--neon)!important;color:#060910!important;font-family:var(--ff-h)!important;font-size:1rem!important;letter-spacing:.08em!important;border:none!important;border-radius:1px!important;text-transform:uppercase!important;padding:.5rem 1.4rem!important;}
.stDownloadButton>button:hover,.stButton>button:hover{background:var(--neon2)!important;}

/* TABS */
.stTabs [data-baseweb="tab"]{font-family:var(--ff-m)!important;font-size:.72rem!important;letter-spacing:.14em!important;color:var(--txt2)!important;}
.stTabs [aria-selected="true"]{color:var(--neon)!important;border-bottom-color:var(--neon)!important;}

/* INPUTS */
.stSelectbox div[data-baseweb="select"]>div,.stTextInput input,.stTextArea textarea,.stNumberInput input{background:var(--ink2)!important;border-color:var(--wire)!important;color:var(--txt0)!important;font-family:var(--ff-m)!important;}
[data-testid="stFileUploader"]{background:var(--ink1);border:2px dashed var(--wire2);border-radius:2px;}

/* DATAFRAME */
[data-testid="stDataFrame"]{background:var(--ink1)!important;}

/* ALERT overrides */
.stAlert{border-radius:1px!important;}

/* RECOMMENDATION ITEM */
.rec-item{display:flex;gap:.8rem;align-items:flex-start;background:var(--ink1);border:1px solid var(--wire);border-left:3px solid;padding:.9rem 1.1rem;margin-bottom:.4rem;font-size:.88rem;color:var(--txt1);line-height:1.55;}
.rec-item.HIGH{border-left-color:var(--danger);}
.rec-item.MEDIUM{border-left-color:var(--warn);}
.rec-item.LOW{border-left-color:var(--ok);}
.rec-num{font-family:var(--ff-m);font-size:.65rem;color:var(--txt3);flex-shrink:0;padding-top:.15rem;}
</style>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ════════════════════════════════════════════════════════════════════════════
# Exact class names from YOLOv8_Small_RDD.pt (CRDDC2022 Japan+India)
CLASSES = [
    "Longitudinal Crack",   # 0
    "Transverse Crack",     # 1
    "Alligator Crack",      # 2
    "Potholes",             # 3
]

CLASS_META = {
    "Longitudinal Crack": {"color": "#00c8f0", "risk": "MEDIUM"},
    "Transverse Crack":   {"color": "#f59e0b", "risk": "MEDIUM"},
    "Alligator Crack":    {"color": "#ef4444", "risk": "HIGH"},
    "Potholes":           {"color": "#a78bfa", "risk": "HIGH"},
}

SEV_CFG = {
    "LOW": {
        "color":    "#22c55e",
        "max_pct":  10,
        "priority": "Scheduled Maintenance",
        "timeline": "Within 6 months",
        "cost":     "₹10,000 – ₹40,000",
    },
    "MEDIUM": {
        "color":    "#f59e0b",
        "max_pct":  20,
        "priority": "Priority Repair",
        "timeline": "Within 30 days",
        "cost":     "₹50,000 – ₹1,50,000",
    },
    "HIGH": {
        "color":    "#ef4444",
        "max_pct":  100,
        "priority": "Emergency Repair",
        "timeline": "Immediate",
        "cost":     "₹2,00,000 – ₹5,00,000+",
    },
}

RECS = {
    "LOW": [
        "Apply preventive surface sealant to halt micro-crack propagation.",
        "Schedule routine visual inspection every 3–6 months.",
        "Clear drainage channels adjacent to damaged zones.",
        "Log GPS coordinates in GIS maintenance database for next cycle.",
    ],
    "MEDIUM": [
        "Deploy crack-sealing compound within 30 days to prevent alligator fatigue.",
        "Pothole patching with hot-mix asphalt in all affected segments.",
        "Conduct Falling Weight Deflectometer (FWD) test for sub-base assessment.",
        "Install temporary speed reduction advisory signage near damage area.",
        "Re-inspect after monsoon season — water accelerates deterioration.",
    ],
    "HIGH": [
        "Issue immediate road closure advisory for heavily damaged lanes.",
        "Full-depth reclamation or mill-and-overlay resurfacing is mandatory.",
        "Commission structural engineering assessment for sub-base failure.",
        "Notify PWD / Municipal Corporation within 24 hours with this report.",
        "Install reflective barricades and delineators before repair crew arrives.",
        "File documentation for smart-city infrastructure fund or insurance claims.",
    ],
}

# ════════════════════════════════════════════════════════════════════════════
# MODEL LOAD
# ════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def load_model(path: Path):
    return YOLO(str(path))

with st.spinner("Loading YOLOv8 model…"):
    download_file(MODEL_URL, MODEL_LOCAL_PATH, expected_size=89569358)
    net = load_model(MODEL_LOCAL_PATH)

# ════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ════════════════════════════════════════════════════════════════════════════
def severity(pct: float) -> str:
    if pct > SEV_CFG["MEDIUM"]["max_pct"]: return "HIGH"
    if pct > SEV_CFG["LOW"]["max_pct"]:    return "MEDIUM"
    return "LOW"


def class_color(label: str) -> str:
    return CLASS_META.get(label, {}).get("color", "#9db8d8")


def run_inference(img_rgb: np.ndarray, conf: float, iou: float):
    """Run YOLOv8 and collect structured detections."""
    img_640 = cv2.resize(img_rgb, (640, 640), interpolation=cv2.INTER_AREA)
    results  = net.predict(img_640, conf=conf, iou=iou, verbose=False)

    counts, confs, boxes, dets = defaultdict(int), defaultdict(list), [], []
    h0, w0 = img_rgb.shape[:2]
    sx, sy  = w0 / 640, h0 / 640

    for r in results:
        for box in r.boxes.cpu().numpy():
            cls   = int(box.cls)
            label = CLASSES[cls] if cls < len(CLASSES) else f"cls_{cls}"
            cf    = float(box.conf)
            x1, y1, x2, y2 = box.xyxy[0]
            # Scale back to original resolution
            bx = [x1 * sx, y1 * sy, x2 * sx, y2 * sy]
            counts[label] += 1
            confs[label].append(cf)
            boxes.append(bx)
            dets.append({"class": label, "conf": cf,
                          "x1": bx[0], "y1": bx[1], "x2": bx[2], "y2": bx[3],
                          "area": (bx[2]-bx[0]) * (bx[3]-bx[1])})

    ann_640  = results[0].plot(line_width=2)
    ann_orig = cv2.resize(ann_640, (w0, h0), interpolation=cv2.INTER_AREA)
    return counts, confs, boxes, dets, ann_orig


def heatmap(img: np.ndarray, boxes: list) -> np.ndarray:
    h, w = img.shape[:2]
    heat = np.zeros((h, w), np.float32)
    for x1, y1, x2, y2 in boxes:
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        heat[y1:y2, x1:x2] += 1
    if heat.max() > 0:
        heat /= heat.max()
    clr = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    clr = cv2.cvtColor(clr, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(img, 0.52, clr, 0.48, 0)


def donut_chart(pct: float, sev: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    fig.patch.set_facecolor("#0c1221")
    ax.set_facecolor("#0c1221")
    color = SEV_CFG[sev]["color"]
    ax.pie(
        [pct, max(100 - pct, 0)],
        colors=[color, "#1a2540"],
        startangle=90,
        counterclock=False,
        wedgeprops=dict(width=0.34, edgecolor="#060910", linewidth=2.5),
        explode=(0.04, 0),
    )
    ax.text(0, 0.1,  f"{pct:.1f}%",   ha="center", va="center",
            fontsize=22, fontweight="bold", color=color, fontfamily="monospace")
    ax.text(0, -0.22, "DAMAGE AREA",  ha="center", va="center",
            fontsize=7, color="#2a3d58", fontfamily="monospace", fontweight="bold")
    ax.set_title("Road Surface Condition", color="#4a6080",
                 fontsize=9, pad=14, fontfamily="monospace")
    plt.tight_layout()
    return fig


def bar_charts(counts: dict, confs: dict) -> plt.Figure:
    labels = list(counts.keys())
    vals   = [counts[l] for l in labels]
    avgc   = [np.mean(confs[l]) * 100 for l in labels]
    colors = [class_color(l) for l in labels]

    fig, axes = plt.subplots(1, 2, figsize=(11, max(2.4, len(labels) * 0.9)))
    fig.patch.set_facecolor("#0c1221")

    for ax in axes:
        ax.set_facecolor("#060910")
        ax.spines[:].set_visible(False)
        ax.tick_params(colors="#2a3d58", labelsize=8)
        for t in ax.get_yticklabels():
            t.set_color("#9db8d8")
            t.set_fontfamily("monospace")

    b1 = axes[0].barh(labels, vals, color=colors, height=0.5, edgecolor="none")
    for bar, v in zip(b1, vals):
        axes[0].text(bar.get_width() + .04, bar.get_y() + bar.get_height() / 2,
                     f"  {v}", va="center", color="#f0f6ff",
                     fontsize=10, fontweight="bold", fontfamily="monospace")
    axes[0].set_xlabel("Detections", color="#2a3d58", fontsize=8, fontfamily="monospace")
    axes[0].set_title("Count by Damage Type", color="#9db8d8",
                      fontsize=10, pad=10, fontfamily="monospace")

    b2 = axes[1].barh(labels, avgc, color=colors, height=0.5, edgecolor="none")
    axes[1].axvline(50, color="#1e304d", linewidth=1, linestyle="--")
    for bar, v in zip(b2, avgc):
        axes[1].text(bar.get_width() + .5, bar.get_y() + bar.get_height() / 2,
                     f"  {v:.1f}%", va="center", color="#f0f6ff",
                     fontsize=9, fontfamily="monospace")
    axes[1].set_xlim(0, 115)
    axes[1].set_xlabel("Avg Confidence (%)", color="#2a3d58", fontsize=8, fontfamily="monospace")
    axes[1].set_title("Avg Confidence by Class", color="#9db8d8",
                      fontsize=10, pad=10, fontfamily="monospace")

    plt.tight_layout(pad=1.5)
    return fig


def conf_distribution(confs: dict) -> plt.Figure:
    """Box-plot style confidence spread per class."""
    labels = list(confs.keys())
    if not labels:
        return None
    colors = [class_color(l) for l in labels]

    fig, ax = plt.subplots(figsize=(9, max(2, len(labels) * 0.9)))
    fig.patch.set_facecolor("#0c1221")
    ax.set_facecolor("#060910")
    ax.spines[:].set_visible(False)
    ax.tick_params(colors="#2a3d58", labelsize=8)
    for t in ax.get_yticklabels():
        t.set_color("#9db8d8"); t.set_fontfamily("monospace")

    for i, (label, color) in enumerate(zip(labels, colors)):
        vals = [v * 100 for v in confs[label]]
        ax.scatter(vals, [i] * len(vals), color=color, alpha=0.55, s=40, zorder=3)
        ax.plot([min(vals), max(vals)], [i, i], color=color, linewidth=1.5, alpha=0.4)
        ax.scatter([np.mean(vals)], [i], color=color, s=120, marker="D", zorder=4, edgecolors="#060910", linewidth=1)

    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Confidence (%)", color="#2a3d58", fontsize=8, fontfamily="monospace")
    ax.set_title("Confidence Distribution per Class", color="#9db8d8", fontsize=10,
                 pad=10, fontfamily="monospace")
    ax.axvline(50, color="#1e304d", linestyle="--", linewidth=1)
    ax.set_xlim(0, 105)
    ax.set_xticks(range(0, 110, 10))
    plt.tight_layout()
    return fig


def make_report(meta, counts, confs, pct, sev, total):
    sep  = "═" * 66
    thin = "─" * 66
    lines = [
        sep,
        "  ROADSCAN AI — SMART ROAD DAMAGE INSPECTION REPORT",
        "  Deep Learning Infrastructure Analysis · YOLOv8s Architecture",
        sep,
        f"  Report ID      : RSD-{datetime.now().strftime('%Y%m%d%H%M%S')}",
        f"  Timestamp      : {meta['ts']}",
        f"  Model          : YOLOv8_Small_RDD.pt (CRDDC2022 — Japan + India)",
        f"  Conf Threshold : {meta['conf']:.2f}",
        f"  IoU Threshold  : {meta['iou']:.2f}",
        thin,
        "  LOCATION & INSPECTOR",
        thin,
        f"  Road / Site ID : {meta.get('road') or 'Not specified'}",
        f"  GPS Lat, Lon   : {meta.get('lat') or '—'} , {meta.get('lon') or '—'}",
        f"  Inspector Name : {meta.get('inspector') or '—'}",
        f"  Ward / Zone    : {meta.get('ward') or '—'}",
        thin,
        "  DETECTION RESULTS",
        thin,
        f"  {'Damage Class':<28} {'Count':<8} {'Avg Conf':>10} {'Area Share':>12} {'Risk':>8}",
        thin,
    ]
    for cls, cnt in sorted(counts.items(), key=lambda x: -x[1]):
        avg  = np.mean(confs.get(cls, [0])) * 100
        sh   = cnt / total * 100 if total else 0
        risk = CLASS_META.get(cls, {}).get("risk", "—")
        lines.append(f"  {cls:<28} {cnt:<8} {avg:>9.1f}% {sh:>11.1f}% {risk:>8}")
    lines += [
        thin,
        f"  Total Detections    : {total}",
        f"  Estimated Damage    : {pct:.2f}% of road surface",
        f"  Severity Level      : {sev}",
        f"  Repair Priority     : {SEV_CFG[sev]['priority']}",
        f"  Action Timeline     : {SEV_CFG[sev]['timeline']}",
        f"  Estimated Cost      : {SEV_CFG[sev]['cost']}",
        thin,
        "  REPAIR RECOMMENDATIONS",
        thin,
    ]
    for i, r in enumerate(RECS[sev], 1):
        lines.append(f"  {i}. {r}")
    lines += [
        sep,
        "  DISCLAIMER: This report is AI-generated for advisory purposes only.",
        "  All final repair decisions must involve certified road/civil engineers.",
        sep,
        "  RoadScan AI · YOLOv8s · CRDDC2022 · Smart City Infrastructure",
        sep,
    ]
    return "\n".join(lines)


# ════════════════════════════════════════════════════════════════════════════
# PAGE HEADER
# ════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="pg-header">
  <h1>📷 IMAGE DETECTION & ANALYSIS</h1>
  <p>UPLOAD ROAD IMAGE · YOLOV8s INFERENCE · SEVERITY SCORING · GPS MAP · REPORT EXPORT</p>
</div>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## ⚙️ Detection Settings")
    conf_thresh = st.slider("Confidence Threshold", 0.10, 0.90, 0.45, 0.05,
        help="Min score for a detection to appear. Lower = more detections.")
    iou_thresh  = st.slider("IoU / NMS Threshold",  0.10, 0.90, 0.50, 0.05,
        help="Overlap threshold for box suppression.")
    show_hm     = st.checkbox("Show Damage Heatmap",     True)
    show_dist   = st.checkbox("Show Confidence Distribution", True)

    st.markdown("---")
    st.markdown("## 📍 Geolocation")
    latitude  = st.text_input("Latitude",        placeholder="e.g. 13.0827")
    longitude = st.text_input("Longitude",       placeholder="e.g. 80.2707")
    road_name = st.text_input("Road / Site ID",  placeholder="e.g. NH-48 Km 23")

    st.markdown("---")
    st.markdown("## 👷 Inspector Info")
    inspector = st.text_input("Inspector Name")
    ward_no   = st.text_input("Ward / Zone")

    st.markdown("---")
    st.markdown(
        "<div style='font-family:monospace;font-size:.66rem;color:#2a3d58;'>"
        "RoadScan AI · YOLOv8s<br>CRDDC2022 · Streamlit<br>Final Year Project</div>",
        unsafe_allow_html=True
    )

# ════════════════════════════════════════════════════════════════════════════
# UPLOAD
# ════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="sec">Input — Road Photograph</div>', unsafe_allow_html=True)
col_up, col_hint = st.columns([2, 1])

with col_up:
    image_file = st.file_uploader("Upload road image",
                                   type=["jpg", "jpeg", "png", "bmp"],
                                   label_visibility="collapsed")
with col_hint:
    st.markdown("""
    **📸 Image guidelines**
    - Daylight / well-lit capture
    - Resolution ≥ 640 × 640 px
    - Minimal motion blur
    - Top-down or near-nadir view

    **🎯 Detectable classes**
    - 🔵 Longitudinal Crack
    - 🟡 Transverse Crack
    - 🔴 Alligator Crack
    - 🟣 Potholes
    """)

# ════════════════════════════════════════════════════════════════════════════
# MAIN ANALYSIS
# ════════════════════════════════════════════════════════════════════════════
if image_file is not None:
    ts    = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    img   = Image.open(image_file).convert("RGB")
    img_a = np.array(img)
    H, W  = img_a.shape[:2]

    # ── INFERENCE ────────────────────────────────────────────────────────
    with st.spinner("Running YOLOv8s inference…"):
        t0 = time.perf_counter()
        counts, confs, boxes, dets, annotated = run_inference(img_a, conf_thresh, iou_thresh)
        elapsed = time.perf_counter() - t0

    st.success(f"✓ Detection complete — {elapsed:.2f}s · {sum(counts.values())} objects found")

    # ── METRICS ──────────────────────────────────────────────────────────
    total_det = sum(counts.values())
    img_area  = H * W
    dmg_area  = sum((b[2]-b[0])*(b[3]-b[1]) for b in boxes)
    dmg_pct   = min((dmg_area / img_area * 100) if img_area else 0, 100.0)
    sev       = severity(dmg_pct)
    sev_c     = SEV_CFG[sev]

    # Average confidence across all detections
    all_confs = [c for v in confs.values() for c in v]
    avg_conf  = np.mean(all_confs) * 100 if all_confs else 0

    kpi_mod = {"HIGH": "red", "MEDIUM": "amber", "LOW": "green"}[sev]

    st.markdown(f"""
    <div class="kpi-grid">
      <div class="kpi neon">
        <div class="lbl">Total Detections</div>
        <div class="val">{total_det}</div>
        <div class="sub">{len(counts)} damage class{"es" if len(counts) != 1 else ""}</div>
      </div>
      <div class="kpi neon">
        <div class="lbl">Damage Coverage</div>
        <div class="val">{dmg_pct:.1f}%</div>
        <div class="sub">of total road surface area</div>
      </div>
      <div class="kpi neon">
        <div class="lbl">Avg Confidence</div>
        <div class="val">{avg_conf:.0f}%</div>
        <div class="sub">across all detections</div>
      </div>
      <div class="kpi {kpi_mod}">
        <div class="lbl">Severity Level</div>
        <div class="val">{sev}</div>
        <div class="sub">{sev_c['priority']}</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── IMAGE TABS ────────────────────────────────────────────────────────
    st.markdown('<div class="sec">Visual Detection Output</div>', unsafe_allow_html=True)
    tab1, tab2, tab3 = st.tabs(["🔍 Bounding Box Detection", "🌡️ Damage Heatmap", "🖼️ Original"])

    with tab1:
        st.image(annotated, use_column_width=True,
                 caption=f"YOLOv8s Detection — CRDDC2022 Model · conf≥{conf_thresh} · IoU={iou_thresh}")
    with tab2:
        if boxes and show_hm:
            st.image(heatmap(img_a, boxes), use_column_width=True,
                     caption="Damage Concentration Heatmap (INFERNO) — brighter = higher density")
        else:
            st.image(img_a, use_column_width=True)
            if not boxes:
                st.info("No detections to build heatmap.")
    with tab3:
        st.image(img_a, use_column_width=True, caption="Original Uploaded Image")

    # ── DAMAGE BREAKDOWN ─────────────────────────────────────────────────
    st.markdown('<div class="sec">Damage Class Breakdown</div>', unsafe_allow_html=True)
    col_l, col_r = st.columns([1, 1])

    with col_l:
        if counts:
            for cls, cnt in sorted(counts.items(), key=lambda x: -x[1]):
                share = cnt / total_det * 100 if total_det else 0
                color = class_color(cls)
                avgc  = np.mean(confs[cls]) * 100
                badge_bg = color
                st.markdown(f"""
                <div class="dmg-row">
                  <div class="dot" style="background:{color};"></div>
                  <div class="dmg-label">{cls.upper()}</div>
                  <div class="dmg-conf">conf {avgc:.0f}%</div>
                  <div class="dmg-badge" style="background:{color}20;color:{color};border:1px solid {color}40;">{cnt}</div>
                </div>
                <div class="prog-track">
                  <div class="prog-bar" style="width:{share:.0f}%;background:{color};"></div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.success("✅ No structural damage detected — road surface appears intact.")

    with col_r:
        if counts:
            fig_bars = bar_charts(counts, confs)
            st.pyplot(fig_bars, use_container_width=True)

    # ── CONFIDENCE DISTRIBUTION ───────────────────────────────────────────
    if show_dist and counts:
        st.markdown('<div class="sec">Confidence Distribution</div>', unsafe_allow_html=True)
        fig_dist = conf_distribution(confs)
        if fig_dist:
            st.pyplot(fig_dist, use_container_width=True)

    # ── AREA ANALYSIS & SEVERITY ──────────────────────────────────────────
    st.markdown('<div class="sec">Area Analysis & Severity Assessment</div>', unsafe_allow_html=True)
    col_d, col_s = st.columns([1, 1])

    with col_d:
        st.pyplot(donut_chart(dmg_pct, sev), use_container_width=True)

    with col_s:
        c = sev_c["color"]
        st.markdown(f"""
        <div class="sev-panel">
          <div class="sev-eyebrow">Road Condition Assessment</div>
          <div class="sev-big {sev}">{sev}</div>
          <hr class="sev-hr">
          <table class="sev-table">
            <tr><td>Repair Priority</td><td style="color:{c};">{sev_c['priority']}</td></tr>
            <tr><td>Action Timeline</td><td style="color:{c};">{sev_c['timeline']}</td></tr>
            <tr><td>Estimated Cost (INR)</td><td style="color:#f0f6ff;">{sev_c['cost']}</td></tr>
            <tr><td>Damage Coverage</td><td style="color:#f0f6ff;">{dmg_pct:.2f}%</td></tr>
            <tr><td>Total Detections</td><td style="color:#f0f6ff;">{total_det}</td></tr>
            <tr><td>Unique Damage Types</td><td style="color:#f0f6ff;">{len(counts)}</td></tr>
            <tr><td>Image Resolution</td><td style="color:#f0f6ff;">{W} × {H} px</td></tr>
            <tr><td>Inference Time</td><td style="color:#f0f6ff;">{elapsed:.3f}s</td></tr>
          </table>
        </div>
        """, unsafe_allow_html=True)

    # ── RECOMMENDATIONS ───────────────────────────────────────────────────
    st.markdown('<div class="sec">Decision Support — Repair Recommendations</div>', unsafe_allow_html=True)
    for i, rec in enumerate(RECS[sev], 1):
        st.markdown(f"""
        <div class="rec-item {sev}">
          <span class="rec-num">{i:02d}</span>
          <span>{rec}</span>
        </div>
        """, unsafe_allow_html=True)

    # ── STATISTICS TABLE ──────────────────────────────────────────────────
    if counts:
        st.markdown('<div class="sec">Statistical Summary Table</div>', unsafe_allow_html=True)
        rows = []
        for cls, cnt in sorted(counts.items(), key=lambda x: -x[1]):
            cv = confs[cls]
            rows.append({
                "Damage Class":  cls,
                "Count":         cnt,
                "Share (%)":     f"{cnt / total_det * 100:.1f}",
                "Min Conf (%)":  f"{min(cv) * 100:.1f}",
                "Max Conf (%)":  f"{max(cv) * 100:.1f}",
                "Avg Conf (%)":  f"{np.mean(cv) * 100:.1f}",
                "Std Dev (%)":   f"{np.std(cv) * 100:.1f}" if len(cv) > 1 else "—",
                "Risk Level":    CLASS_META.get(cls, {}).get("risk", "—"),
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    # ── FULL DETECTION LOG ────────────────────────────────────────────────
    with st.expander("📋 Full Detection Log — All Bounding Boxes"):
        if dets:
            log = []
            for i, d in enumerate(dets, 1):
                log.append({
                    "#":          i,
                    "Class":      d["class"],
                    "Conf (%)":   f"{d['conf'] * 100:.1f}",
                    "X1 (px)":    f"{d['x1']:.0f}",
                    "Y1 (px)":    f"{d['y1']:.0f}",
                    "X2 (px)":    f"{d['x2']:.0f}",
                    "Y2 (px)":    f"{d['y2']:.0f}",
                    "Width (px)": f"{d['x2'] - d['x1']:.0f}",
                    "Height (px)":f"{d['y2'] - d['y1']:.0f}",
                    "Area (px²)": f"{d['area']:.0f}",
                })
            st.dataframe(pd.DataFrame(log), hide_index=True, use_container_width=True)
        else:
            st.info("No detections to display.")

    # ── GPS MAP ───────────────────────────────────────────────────────────
    if latitude and longitude:
        st.markdown('<div class="sec">Geospatial — Damage Location</div>', unsafe_allow_html=True)
        try:
            lat_f, lon_f = float(latitude), float(longitude)
            try:
                import folium
                from streamlit_folium import st_folium
                m = folium.Map(location=[lat_f, lon_f], zoom_start=16,
                               tiles="CartoDB dark_matter")

                # Outer pulse circle
                folium.CircleMarker(
                    [lat_f, lon_f], radius=30,
                    color=sev_c["color"], fill=True,
                    fill_color=sev_c["color"], fill_opacity=0.12, weight=1,
                ).add_to(m)

                # Main marker
                folium.CircleMarker(
                    [lat_f, lon_f], radius=12,
                    color=sev_c["color"], fill=True,
                    fill_color=sev_c["color"], fill_opacity=0.55, weight=2.5,
                    popup=folium.Popup(
                        f"""
                        <div style='font-family:monospace;font-size:12px;min-width:220px;'>
                          <b style='font-size:14px;'>{road_name or "Inspection Site"}</b><br><hr>
                          <b>Severity:</b> {sev}<br>
                          <b>Damage Area:</b> {dmg_pct:.1f}%<br>
                          <b>Detections:</b> {total_det}<br>
                          <b>Priority:</b> {sev_c['priority']}<br>
                          <b>Inspector:</b> {inspector or '—'}<br><hr>
                          <b>Lat:</b> {lat_f:.5f}° &nbsp; <b>Lon:</b> {lon_f:.5f}°
                        </div>
                        """,
                        max_width=280
                    ),
                    tooltip=f"🚧 {sev} · {total_det} detections · {dmg_pct:.1f}% damaged"
                ).add_to(m)

                folium.Marker(
                    [lat_f, lon_f],
                    icon=folium.DivIcon(
                        html='<div style="font-size:1.3rem;margin-top:-10px;margin-left:-6px;">🚧</div>'
                    )
                ).add_to(m)

                st_folium(m, width="100%", height=440)

            except ImportError:
                map_df = pd.DataFrame({"lat": [lat_f], "lon": [lon_f]})
                st.map(map_df, zoom=14)
                st.caption("Install `folium` + `streamlit-folium` for the interactive dark map.")

            st.caption(
                f"📍 {road_name or 'Inspection Site'} — "
                f"Lat {lat_f:.5f}°, Lon {lon_f:.5f}° · "
                f"Severity: {sev} · Inspector: {inspector or '—'}"
            )
        except ValueError:
            st.error("Invalid GPS coordinates. Enter valid decimal numbers (e.g. 13.0827, 80.2707).")

    # ── EXPORT ────────────────────────────────────────────────────────────
    st.markdown('<div class="sec">Export & Report Generation</div>', unsafe_allow_html=True)

    meta = {
        "ts": ts, "conf": conf_thresh, "iou": iou_thresh,
        "road": road_name, "lat": latitude, "lon": longitude,
        "inspector": inspector, "ward": ward_no,
    }

    report_txt = make_report(meta, counts, confs, dmg_pct, sev, total_det)

    json_data = {
        **meta,
        "model":              "YOLOv8_Small_RDD.pt",
        "dataset":            "CRDDC2022 Japan+India",
        "total_detections":   total_det,
        "unique_classes":     len(counts),
        "damage_pct":         round(dmg_pct, 3),
        "severity":           sev,
        "priority":           sev_c["priority"],
        "timeline":           sev_c["timeline"],
        "estimated_cost_inr": sev_c["cost"],
        "avg_confidence_pct": round(avg_conf, 1),
        "inference_time_s":   round(elapsed, 3),
        "image_resolution":   {"width": W, "height": H},
        "damage_counts":      dict(counts),
        "avg_conf_per_class": {k: round(float(np.mean(v)) * 100, 1) for k, v in confs.items()},
        "recommendations":    RECS[sev],
        "detections":         dets,
    }

    # Annotated image bytes
    buf = io.BytesIO()
    Image.fromarray(annotated).save(buf, format="JPEG", quality=92)

    fn_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.download_button(
            "📄 Text Report (.txt)", report_txt,
            file_name=f"RoadScan_Report_{fn_ts}.txt",
            mime="text/plain", use_container_width=True,
        )
    with c2:
        st.download_button(
            "📊 JSON Data (.json)", json.dumps(json_data, indent=2),
            file_name=f"RoadScan_Data_{fn_ts}.json",
            mime="application/json", use_container_width=True,
        )
    with c3:
        st.download_button(
            "🖼️ Detected Image (.jpg)", buf.getvalue(),
            file_name=f"RoadScan_Detected_{fn_ts}.jpg",
            mime="image/jpeg", use_container_width=True,
        )

    with st.expander("📄 Preview Full Inspection Report"):
        st.code(report_txt, language=None)

else:
    # ── EMPTY STATE ───────────────────────────────────────────────────────
    st.markdown("""
    <div style="text-align:center;padding:5rem 2rem;">
      <div style="font-size:4rem;margin-bottom:1.5rem;">📷</div>
      <div style="font-family:'Bebas Neue',sans-serif;font-size:3rem;letter-spacing:.06em;
                  background:linear-gradient(105deg,#9db8d8 40%,#00c8f0);
                  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                  margin-bottom:.6rem;">
        UPLOAD A ROAD IMAGE
      </div>
      <div style="font-family:'DM Mono',monospace;font-size:.8rem;color:#2a3d58;letter-spacing:.12em;">
        Supports JPG · JPEG · PNG · BMP<br>
        Configure detection parameters in the sidebar →
      </div>
      <div style="display:flex;justify-content:center;gap:2.5rem;margin-top:3rem;flex-wrap:wrap;">
        <div style="text-align:center;border:1px solid #1e304d;padding:1rem 1.5rem;background:#0c1221;">
          <div style="width:12px;height:12px;border-radius:50%;background:#00c8f0;margin:0 auto .5rem;"></div>
          <div style="font-family:'DM Mono',monospace;font-size:.65rem;color:#4a6080;letter-spacing:.12em;">LONGITUDINAL CRACK</div>
        </div>
        <div style="text-align:center;border:1px solid #1e304d;padding:1rem 1.5rem;background:#0c1221;">
          <div style="width:12px;height:12px;border-radius:50%;background:#f59e0b;margin:0 auto .5rem;"></div>
          <div style="font-family:'DM Mono',monospace;font-size:.65rem;color:#4a6080;letter-spacing:.12em;">TRANSVERSE CRACK</div>
        </div>
        <div style="text-align:center;border:1px solid #1e304d;padding:1rem 1.5rem;background:#0c1221;">
          <div style="width:12px;height:12px;border-radius:50%;background:#ef4444;margin:0 auto .5rem;"></div>
          <div style="font-family:'DM Mono',monospace;font-size:.65rem;color:#4a6080;letter-spacing:.12em;">ALLIGATOR CRACK</div>
        </div>
        <div style="text-align:center;border:1px solid #1e304d;padding:1rem 1.5rem;background:#0c1221;">
          <div style="width:12px;height:12px;border-radius:50%;background:#a78bfa;margin:0 auto .5rem;"></div>
          <div style="font-family:'DM Mono',monospace;font-size:.65rem;color:#4a6080;letter-spacing:.12em;">POTHOLES</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)
