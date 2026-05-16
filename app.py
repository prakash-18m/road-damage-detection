import logging
import html as _html
import io
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
 
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO
 
from sample_utils.download import download_file
 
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
 
MAX_UPLOAD_MB    = 50          
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
 
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=DM+Mono:ital,wght@0,300;0,400;0,500;1,300&family=Barlow:wght@300;400;500;600;700;800;900&display=swap');
 
:root {
  /* Slightly lighter base — less harsh than pure #060910 */
  --ink:    #0f1623; --ink1:  #141e2e; --ink2:  #182234;
  --ink3:   #1e2e47; --wire:  #243352; --wire2: #2e4168;
  --neon:   #00c8f0; --neon2: #00f0b4;
  --warn:   #f59e0b; --danger:#ef4444; --ok:    #22c55e;
  --txt0:   #e8f2ff; --txt1:  #8dafc8; --txt2:  #536d88; --txt3:  #324258;
  --ff-h:  'Bebas Neue', sans-serif;
  --ff-b:  'Barlow', sans-serif;
  --ff-m:  'DM Mono', monospace;
  --radius: 4px;
  --shadow: 0 4px 24px rgba(0,0,0,.45);
}
 
html, body, [class*="css"] {
  font-family: var(--ff-b) !important;
  background: var(--ink) !important;
  color: var(--txt0) !important;
}
.stApp { background: var(--ink) !important; }
#MainMenu, footer, header { visibility: hidden; }
 
/* Sidebar */
section[data-testid="stSidebar"] {
  background: var(--ink1) !important;
  border-right: 1px solid var(--wire) !important;
}
section[data-testid="stSidebar"] .stMarkdown { color: var(--txt1); }
 
/* ── PAGE HEADER ── */
.pg-header {
  background: var(--ink1);
  border: 1px solid var(--wire);
  border-top: 3px solid var(--neon);
  padding: 1.8rem 2.4rem;
  margin-bottom: 1.5rem;
  position: relative;
  overflow: hidden;
  border-radius: var(--radius);
  box-shadow: var(--shadow);
}
.pg-header::after {
  content: 'IMG';
  position: absolute; right: 1.5rem; bottom: -1rem;
  font-family: var(--ff-h); font-size: 6rem;
  color: rgba(0,200,240,.05); pointer-events: none;
}
.pg-header h1 {
  font-family: var(--ff-h); font-size: 2.2rem;
  letter-spacing: .06em; margin: 0 0 .3rem; color: var(--txt0);
}
.pg-header p {
  font-family: var(--ff-m); font-size: .7rem;
  color: var(--txt2); letter-spacing: .14em; margin: 0;
}
 
/* ── SECTION DIVIDER ── */
.sec {
  display: flex; align-items: center; gap: .9rem;
  margin: 2rem 0 1rem;
  font-family: var(--ff-m); font-size: .66rem;
  letter-spacing: .22em; color: var(--txt3); text-transform: uppercase;
}
.sec::before { content:''; width:3px; height:13px; background:var(--neon); flex-shrink:0; }
.sec::after  { content:''; flex:1; height:1px; background:var(--wire); }
 
/* ── KPI GRID ── */
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 1px;
  background: var(--wire);
  border: 1px solid var(--wire);
  margin: 1.2rem 0 1.8rem;
  border-radius: var(--radius);
  overflow: hidden;
  box-shadow: var(--shadow);
}
.kpi {
  background: var(--ink1);
  padding: 1.2rem 1.3rem;
  position: relative; overflow: hidden;
}
.kpi::after {
  content:''; position:absolute; bottom:0; right:0;
  width:60px; height:60px;
  background: radial-gradient(circle at 100% 100%, rgba(0,200,240,.07), transparent);
}
.kpi.red::after   { background: radial-gradient(circle at 100% 100%, rgba(239,68,68,.08),  transparent); }
.kpi.amber::after { background: radial-gradient(circle at 100% 100%, rgba(245,158,11,.08), transparent); }
.kpi.green::after { background: radial-gradient(circle at 100% 100%, rgba(34,197,94,.08),  transparent); }
.kpi .lbl { font-family:var(--ff-m); font-size:.6rem; letter-spacing:.18em; color:var(--txt3); text-transform:uppercase; }
.kpi .val { font-family:var(--ff-h); font-size:2.2rem; letter-spacing:.04em; line-height:1.1; margin:.1rem 0; }
.kpi .sub { font-size:.76rem; color:var(--txt2); }
.kpi.neon  .val { color: var(--neon); }
.kpi.red   .val { color: var(--danger); }
.kpi.amber .val { color: var(--warn); }
.kpi.green .val { color: var(--ok); }
 
/* ── DAMAGE ROWS ── */
.dmg-row {
  display:flex; align-items:center; gap:.7rem;
  background: var(--ink1); border:1px solid var(--wire);
  border-bottom:none; padding:.65rem 1.1rem;
  font-family:var(--ff-m); font-size:.78rem;
}
.dmg-row:last-of-type { border-bottom:1px solid var(--wire); }
.dot { width:8px; height:8px; border-radius:50%; flex-shrink:0; }
.dmg-label { flex:1; color:var(--txt0); letter-spacing:.04em; }
.dmg-conf  { color:var(--txt3); font-size:.7rem; min-width:60px; text-align:right; }
.dmg-badge {
  font-family:var(--ff-m); font-size:.72rem; font-weight:500;
  padding:2px 10px; min-width:30px; text-align:center; letter-spacing:.04em;
}
.prog-track { height:3px; background:var(--ink3); margin-bottom:.3rem; }
.prog-bar   { height:3px; }
 
/* ── SEVERITY PANEL ── */
.sev-panel {
  background:var(--ink1); border:1px solid var(--wire);
  padding:1.5rem 1.6rem; border-radius:var(--radius);
}
.sev-eyebrow { font-family:var(--ff-m); font-size:.6rem; letter-spacing:.2em; color:var(--txt3); text-transform:uppercase; margin-bottom:.4rem; }
.sev-big { font-family:var(--ff-h); font-size:3rem; letter-spacing:.06em; line-height:1; }
.sev-big.LOW    { color: var(--ok); }
.sev-big.MEDIUM { color: var(--warn); }
.sev-big.HIGH   { color: var(--danger); }
hr.sev-hr { border:none; border-top:1px solid var(--wire); margin:1rem 0; }
.sev-table { width:100%; font-family:var(--ff-m); font-size:.74rem; border-collapse:collapse; }
.sev-table td { padding:.32rem 0; vertical-align:top; }
.sev-table td:first-child { color:var(--txt2); width:50%; }
.sev-table td:last-child  { font-weight:500; }
 
/* ── BUTTONS ── */
.stDownloadButton>button, .stButton>button {
  background: var(--neon) !important; color: #060910 !important;
  font-family: var(--ff-h) !important; font-size: 1rem !important;
  letter-spacing: .08em !important; border: none !important;
  border-radius: 2px !important; text-transform: uppercase !important;
  padding: .5rem 1.4rem !important;
  transition: background .2s ease !important;
}
.stDownloadButton>button:hover, .stButton>button:hover {
  background: var(--neon2) !important;
}
 
/* ── TABS ── */
.stTabs [data-baseweb="tab"] {
  font-family: var(--ff-m) !important; font-size:.72rem !important;
  letter-spacing:.14em !important; color:var(--txt2) !important;
}
.stTabs [aria-selected="true"] {
  color: var(--neon) !important; border-bottom-color: var(--neon) !important;
}
 
/* ── FORM INPUTS ── */
.stSelectbox div[data-baseweb="select"]>div,
.stTextInput input,
.stTextArea textarea,
.stNumberInput input {
  background: var(--ink2) !important;
  border-color: var(--wire) !important;
  color: var(--txt0) !important;
  font-family: var(--ff-m) !important;
}
 
/* ── FILE UPLOADER ── */
[data-testid="stFileUploader"] {
  background: var(--ink1);
  border: 2px dashed var(--wire2);
  border-radius: var(--radius);
  transition: border-color .2s ease;
}
[data-testid="stFileUploader"]:hover { border-color: var(--neon); }
 
/* ── DATAFRAME ── */
[data-testid="stDataFrame"] { background: var(--ink1) !important; }
 
/* ── ALERT ── */
.stAlert { border-radius: var(--radius) !important; }
 
/* ── RECOMMENDATION ── */
.rec-item {
  display:flex; gap:.8rem; align-items:flex-start;
  background: var(--ink1); border:1px solid var(--wire); border-left:3px solid;
  padding:.9rem 1.1rem; margin-bottom:.4rem;
  font-size:.88rem; color:var(--txt1); line-height:1.55;
  border-radius: 0 var(--radius) var(--radius) 0;
  transition: background .15s;
}
.rec-item:hover { background: var(--ink2); }
.rec-item.HIGH   { border-left-color: var(--danger); }
.rec-item.MEDIUM { border-left-color: var(--warn);   }
.rec-item.LOW    { border-left-color: var(--ok);     }
.rec-num { font-family:var(--ff-m); font-size:.65rem; color:var(--txt3); flex-shrink:0; padding-top:.15rem; }
 
/* ── INFO BANNER ── */
.info-banner {
  background: var(--ink1); border:1px solid var(--wire2);
  border-left:3px solid var(--neon); padding:.8rem 1.1rem;
  font-family:var(--ff-m); font-size:.72rem; color:var(--txt2);
  margin-bottom:1rem; letter-spacing:.04em;
  border-radius: 0 var(--radius) var(--radius) 0;
}
 
/* ── EMPTY STATE ── */
.empty-state { text-align:center; padding:5rem 2rem; }
.empty-icon  { font-size:4rem; margin-bottom:1.5rem; }
.empty-title {
  font-family:var(--ff-h); font-size:3rem; letter-spacing:.06em;
  background: linear-gradient(105deg,#8dafc8 30%,#00c8f0);
  -webkit-background-clip:text; -webkit-text-fill-color:transparent;
  margin-bottom:.6rem;
}
.empty-sub { font-family:var(--ff-m); font-size:.78rem; color:var(--txt3); letter-spacing:.12em; line-height:1.8; }
.class-pill {
  display:inline-flex; flex-direction:column; align-items:center;
  border:1px solid var(--wire); padding:.9rem 1.4rem;
  background:var(--ink1); border-radius:var(--radius);
  margin:.3rem;
}
.class-pill .dot2 { width:10px; height:10px; border-radius:50%; margin-bottom:.5rem; }
.class-pill span  { font-family:var(--ff-m); font-size:.63rem; color:var(--txt2); letter-spacing:.1em; }
</style>
""", unsafe_allow_html=True)
 
CLASSES = [
    "Longitudinal Crack",   
    "Transverse Crack",     
    "Alligator Crack",      
    "Potholes",             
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
 
 
def safe_mean(values: list) -> float:
    """Return mean of list; 0.0 if list is empty — prevents np.mean([]) RuntimeWarning."""
    return float(np.mean(values)) if values else 0.0
 
 
def safe_std(values: list) -> float:
    """Return std-dev; '—' rendered externally when < 2 items."""
    return float(np.std(values)) if len(values) > 1 else 0.0
 
 
def class_color(label: str) -> str:
    return CLASS_META.get(label, {}).get("color", "#9db8d8")
 
 
def severity(pct: float) -> str:
    if pct > SEV_CFG["MEDIUM"]["max_pct"]:
        return "HIGH"
    if pct > SEV_CFG["LOW"]["max_pct"]:
        return "MEDIUM"
    return "LOW"
 
 
def compute_damage_pct(boxes: list, H: int, W: int) -> float:
    """
    Use a binary pixel mask to avoid double-counting overlapping boxes.
    This gives a truer estimate of damaged area percentage.
    """
    if not boxes or H == 0 or W == 0:
        return 0.0
    mask = np.zeros((H, W), dtype=np.uint8)
    for x1, y1, x2, y2 in boxes:
        x1c, y1c = max(0, int(x1)), max(0, int(y1))
        x2c, y2c = min(W, int(x2)), min(H, int(y2))
        if x2c > x1c and y2c > y1c:
            mask[y1c:y2c, x1c:x2c] = 1
    damaged_pixels = int(mask.sum())
    total_pixels   = H * W
    return min(damaged_pixels / total_pixels * 100, 100.0)
 
 
def numpy_to_python(obj):
    """Recursively convert numpy scalars/arrays to native Python for JSON serialisation."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: numpy_to_python(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [numpy_to_python(v) for v in obj]
    return obj
 
 
# ── Model loading ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model(path: Path):
    return YOLO(str(path))
 
 
with st.spinner("Loading YOLOv8 model…"):
    download_file(MODEL_URL, MODEL_LOCAL_PATH, expected_size=89569358)
    net = load_model(MODEL_LOCAL_PATH)
 
 

def run_inference(img_rgb: np.ndarray, conf: float, iou: float):
    """
    Run YOLOv8 inference with safe handling for zero-detection images.
 
    Returns
    -------
    counts    : dict[str, int]
    confs     : dict[str, list[float]]
    boxes     : list[[x1,y1,x2,y2]]  — in original pixel coords
    dets      : list[dict]
    annotated : np.ndarray RGB
    """
    results = net.predict(
        source=img_rgb,
        conf=conf,
        iou=iou,
        imgsz=640,
        verbose=False,
    )
 
    counts: dict = defaultdict(int)
    confs:  dict = defaultdict(list)
    boxes:  list = []
    dets:   list = []
 
    if not results:
        return counts, confs, boxes, dets, img_rgb.copy()
 
    for r in results:
        if r.boxes is None:
            continue
        for box in r.boxes.cpu().numpy():
            cls   = int(box.cls)
            label = CLASSES[cls] if 0 <= cls < len(CLASSES) else f"class_{cls}"
            cf    = float(box.conf)
 
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
 
            counts[label] += 1
            confs[label].append(cf)
            boxes.append([x1, y1, x2, y2])
            dets.append({
                "class": label,
                "conf":  cf,
                "x1":    x1,
                "y1":    y1,
                "x2":    x2,
                "y2":    y2,
                "area":  (x2 - x1) * (y2 - y1),
            })
 
    ann_bgr  = results[0].plot(line_width=2)
    annotated = cv2.cvtColor(ann_bgr, cv2.COLOR_BGR2RGB)
 
    annotated = np.clip(annotated, 0, 255).astype(np.uint8)
 
    return dict(counts), dict(confs), boxes, dets, annotated
 
 
def heatmap(img: np.ndarray, boxes: list) -> np.ndarray:
    """Damage concentration heatmap using INFERNO colormap."""
    if not boxes:
        return img.copy()
    h, w = img.shape[:2]
    heat = np.zeros((h, w), np.float32)
    for x1, y1, x2, y2 in boxes:
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 > x1 and y2 > y1:
            heat[y1:y2, x1:x2] += 1.0
    if heat.max() > 0:
        heat /= heat.max()
    clr = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    clr = cv2.cvtColor(clr, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(img, 0.52, clr, 0.48, 0)
 
 
def donut_chart(pct: float, sev: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    fig.patch.set_facecolor("#141e2e")
    ax.set_facecolor("#141e2e")
    color = SEV_CFG[sev]["color"]
    ax.pie(
        [pct, max(100 - pct, 0)],
        colors=[color, "#1e2e47"],
        startangle=90,
        counterclock=False,
        wedgeprops=dict(width=0.34, edgecolor="#0f1623", linewidth=2.5),
        explode=(0.04, 0),
    )
    ax.text(0,  0.10, f"{pct:.1f}%",   ha="center", va="center",
            fontsize=22, fontweight="bold", color=color, fontfamily="monospace")
    ax.text(0, -0.22, "DAMAGE AREA",   ha="center", va="center",
            fontsize=7,  color="#324258", fontfamily="monospace", fontweight="bold")
    ax.set_title("Road Surface Condition", color="#536d88",
                 fontsize=9, pad=14, fontfamily="monospace")
    plt.tight_layout()
    return fig
 
 
def bar_charts(counts: dict, confs: dict) -> plt.Figure:
    if not counts:
        return None
    labels = list(counts.keys())
    vals   = [counts[l] for l in labels]
    avgc   = [safe_mean(confs.get(l, [])) * 100 for l in labels]
    colors = [class_color(l) for l in labels]
 
    n_rows = max(2, len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(11, n_rows * 0.9))
    fig.patch.set_facecolor("#141e2e")
 
    for ax in axes:
        ax.set_facecolor("#0f1623")
        ax.spines[:].set_visible(False)
        ax.tick_params(colors="#324258", labelsize=8)
        for t in ax.get_yticklabels():
            t.set_color("#8dafc8")
            t.set_fontfamily("monospace")
 
    max_count = max(vals) if vals else 1
    b1 = axes[0].barh(labels, vals, color=colors, height=0.5, edgecolor="none")
    axes[0].set_xlim(0, max_count * 1.3)  
    for bar, v in zip(b1, vals):
        axes[0].text(bar.get_width() + max_count * 0.03,
                     bar.get_y() + bar.get_height() / 2,
                     f"  {v}", va="center", color="#e8f2ff",
                     fontsize=10, fontweight="bold", fontfamily="monospace")
    axes[0].set_xlabel("Detections", color="#324258", fontsize=8, fontfamily="monospace")
    axes[0].set_title("Count by Damage Type", color="#8dafc8",
                      fontsize=10, pad=10, fontfamily="monospace")
 
    b2 = axes[1].barh(labels, avgc, color=colors, height=0.5, edgecolor="none")
    axes[1].axvline(50, color="#243352", linewidth=1, linestyle="--")
    axes[1].set_xlim(0, 120)
    for bar, v in zip(b2, avgc):
        axes[1].text(bar.get_width() + 1.5,
                     bar.get_y() + bar.get_height() / 2,
                     f"  {v:.1f}%", va="center", color="#e8f2ff",
                     fontsize=9, fontfamily="monospace")
    axes[1].set_xlabel("Avg Confidence (%)", color="#324258", fontsize=8, fontfamily="monospace")
    axes[1].set_title("Avg Confidence by Class", color="#8dafc8",
                      fontsize=10, pad=10, fontfamily="monospace")
 
    plt.tight_layout(pad=1.5)
    return fig
 
 
def conf_distribution(confs: dict) -> plt.Figure | None:
    """Strip-plot style confidence spread per class."""
    labels = [k for k, v in confs.items() if v]  
    if not labels:
        return None
    colors = [class_color(l) for l in labels]
 
    fig, ax = plt.subplots(figsize=(9, max(2, len(labels) * 0.9)))
    fig.patch.set_facecolor("#141e2e")
    ax.set_facecolor("#0f1623")
    ax.spines[:].set_visible(False)
    ax.tick_params(colors="#324258", labelsize=8)
    for t in ax.get_yticklabels():
        t.set_color("#8dafc8")
        t.set_fontfamily("monospace")
 
    for i, (label, color) in enumerate(zip(labels, colors)):
        vals = [v * 100 for v in confs[label]]
        ax.scatter(vals, [i] * len(vals), color=color, alpha=0.55, s=40, zorder=3)
        if len(vals) > 1:
            ax.plot([min(vals), max(vals)], [i, i],
                    color=color, linewidth=1.5, alpha=0.4)
        mean_val = safe_mean(vals)
        ax.scatter([mean_val], [i], color=color, s=120, marker="D", zorder=4,
                   edgecolors="#0f1623", linewidth=1)
 
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Confidence (%)", color="#324258", fontsize=8, fontfamily="monospace")
    ax.set_title("Confidence Distribution per Class", color="#8dafc8",
                 fontsize=10, pad=10, fontfamily="monospace")
    ax.axvline(50, color="#243352", linestyle="--", linewidth=1)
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
    ]
 
    if counts:
        lines.append(
            f"  {'Damage Class':<28} {'Count':<8} {'Avg Conf':>10} {'Area Share':>12} {'Risk':>8}"
        )
        lines.append(thin)
        for cls, cnt in sorted(counts.items(), key=lambda x: -x[1]):
            avg  = safe_mean(confs.get(cls, [])) * 100
            sh   = cnt / total * 100 if total else 0
            risk = CLASS_META.get(cls, {}).get("risk", "—")
            lines.append(
                f"  {cls:<28} {cnt:<8} {avg:>9.1f}% {sh:>11.1f}% {risk:>8}"
            )
    else:
        lines.append("  No damage detected above the configured confidence threshold.")
 
    lines += [
        thin,
        f"  Total Detections    : {total}",
        f"  Estimated Damage    : {pct:.2f}% of road surface (mask-based)",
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
 
 

st.markdown("""
<div class="pg-header">
  <h1>📷 IMAGE DETECTION &amp; ANALYSIS</h1>
  <p>UPLOAD ROAD IMAGE · YOLOV8S INFERENCE · SEVERITY SCORING · GPS MAP · REPORT EXPORT</p>
</div>
""", unsafe_allow_html=True)
 
with st.sidebar:
    st.markdown("## ⚙️ Detection Settings")
 
    conf_thresh = st.slider(
        "Confidence Threshold", 0.10, 0.90, 0.25, 0.05,
        help="Min score for a detection to appear. Lower = more detections. "
             "Default 0.25 gives better recall on road damage.",
    )
    iou_thresh = st.slider(
        "IoU / NMS Threshold", 0.10, 0.90, 0.50, 0.05,
        help="Overlap threshold for non-maximum suppression.",
    )
    show_hm   = st.checkbox("Show Damage Heatmap",           value=True)
    show_dist = st.checkbox("Show Confidence Distribution",  value=True)
 
    st.markdown("---")
    st.markdown("## 📍 Geolocation")
    latitude  = st.text_input("Latitude",       placeholder="e.g. 13.0827")
    longitude = st.text_input("Longitude",      placeholder="e.g. 80.2707")
    road_name = st.text_input("Road / Site ID", placeholder="e.g. NH-48 Km 23")
 
    st.markdown("---")
    st.markdown("## 👷 Inspector Info")
    inspector = st.text_input("Inspector Name")
    ward_no   = st.text_input("Ward / Zone")
 
    st.markdown("---")
    st.markdown(
        "<div style='font-family:monospace;font-size:.66rem;color:#324258;'>"
        "RoadScan AI · YOLOv8s<br>CRDDC2022 · Streamlit<br>Final Year Project</div>",
        unsafe_allow_html=True,
    )
 
st.markdown('<div class="sec">Input — Road Photograph</div>', unsafe_allow_html=True)
col_up, col_hint = st.columns([2, 1])
 
with col_up:
    image_file = st.file_uploader(
        "Upload road image",
        type=["jpg", "jpeg", "png", "bmp"],
        label_visibility="collapsed",
    )
 
with col_hint:
    st.markdown("""
**📸 Image guidelines**
- Daylight / well-lit capture
- Resolution ≥ 640 × 640 px recommended
- Minimal motion blur
- Top-down or near-nadir view
- Any aspect ratio supported ✅
 
**🎯 Detectable classes**
- 🔵 Longitudinal Crack
- 🟡 Transverse Crack
- 🔴 Alligator Crack
- 🟣 Potholes
""")
 

if image_file is not None:
 
    file_bytes = image_file.read()
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        st.warning(
            f"⚠️ File size ({len(file_bytes)/1024/1024:.1f} MB) exceeds {MAX_UPLOAD_MB} MB. "
            "Inference may be slow. Consider resizing the image before uploading."
        )
    image_file.seek(0) 
 
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
 
    try:
        pil_img = Image.open(image_file).convert("RGB")
        img_a   = np.array(pil_img)
        pil_img.close()
    except Exception as exc:
        st.error(f"❌ Could not open image: {exc}")
        st.stop()
 
    H, W = img_a.shape[:2]
 
    st.markdown(
        '<div class="info-banner">'
        '✅ <strong>Inference pipeline:</strong> Image passed at original resolution '
        f'({W} × {H} px). YOLOv8 letterboxes internally — aspect ratio preserved, '
        'bounding boxes correctly mapped back to original coordinates. '
        'Damage area uses pixel-mask union (no double-counting).'
        '</div>',
        unsafe_allow_html=True,
    )
 
    with st.spinner("Running YOLOv8s inference…"):
        t0 = time.perf_counter()
        try:
            counts, confs, boxes, dets, annotated = run_inference(
                img_a, conf_thresh, iou_thresh
            )
        except Exception as exc:
            st.error(f"❌ Inference failed: {exc}")
            logger.exception("Inference error")
            st.stop()
        elapsed = time.perf_counter() - t0
 
    total_det = sum(counts.values())
 
    if total_det > 0:
        st.success(
            f"✓ Detection complete — {elapsed:.2f}s · {total_det} object(s) found"
        )
    else:
        st.info(
            f"✓ Inference complete — {elapsed:.2f}s · No damage detected at "
            f"conf ≥ {conf_thresh:.2f}. Try lowering the Confidence Threshold in the sidebar."
        )
 
    dmg_pct  = compute_damage_pct(boxes, H, W)   
    sev      = severity(dmg_pct)
    sev_c    = SEV_CFG[sev]
 
    all_confs = [c for v in confs.values() for c in v]
    avg_conf  = safe_mean(all_confs) * 100
 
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
        <div class="sub">of road surface (mask union)</div>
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
 
    st.markdown('<div class="sec">Visual Detection Output</div>', unsafe_allow_html=True)
    tab1, tab2, tab3 = st.tabs(
        ["🔍 Bounding Box Detection", "🌡️ Damage Heatmap", "🖼️ Original"]
    )
 
    with tab1:
        st.image(
            annotated,
            use_container_width=True,
            caption=(
                f"YOLOv8s Detection · conf ≥ {conf_thresh} · IoU = {iou_thresh} · "
                f"Original {W}×{H} px"
            ),
        )
    with tab2:
        if boxes and show_hm:
            st.image(
                heatmap(img_a, boxes),
                use_container_width=True,
                caption="Damage Concentration Heatmap (INFERNO) — brighter = higher density",
            )
        else:
            st.image(img_a, use_container_width=True)
            if not boxes:
                st.info("No detections — nothing to build heatmap from.")
    with tab3:
        st.image(img_a, use_container_width=True,
                 caption=f"Original Uploaded Image — {W}×{H} px")
 
    st.markdown('<div class="sec">Damage Class Breakdown</div>', unsafe_allow_html=True)
    col_l, col_r = st.columns([1, 1])
 
    with col_l:
        if counts:
            for cls, cnt in sorted(counts.items(), key=lambda x: -x[1]):
                share = cnt / total_det * 100 if total_det else 0
                color = class_color(cls)
                avgc  = safe_mean(confs.get(cls, [])) * 100
                st.markdown(f"""
                <div class="dmg-row">
                  <div class="dot" style="background:{color};"></div>
                  <div class="dmg-label">{cls.upper()}</div>
                  <div class="dmg-conf">conf {avgc:.0f}%</div>
                  <div class="dmg-badge"
                       style="background:{color}22;color:{color};border:1px solid {color}50;">
                    {cnt}
                  </div>
                </div>
                <div class="prog-track">
                  <div class="prog-bar" style="width:{share:.1f}%;background:{color};"></div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.success("✅ No structural damage detected — road surface appears intact.")
 
    with col_r:
        if counts:
            fig_bars = bar_charts(counts, confs)
            if fig_bars:
                st.pyplot(fig_bars, use_container_width=True)
                plt.close(fig_bars)
 
    if show_dist and counts:
        st.markdown(
            '<div class="sec">Confidence Distribution</div>', unsafe_allow_html=True
        )
        fig_dist = conf_distribution(confs)
        if fig_dist:
            st.pyplot(fig_dist, use_container_width=True)
            plt.close(fig_dist)
 
    st.markdown(
        '<div class="sec">Area Analysis &amp; Severity Assessment</div>',
        unsafe_allow_html=True,
    )
    col_d, col_s = st.columns([1, 1])
 
    with col_d:
        fig_donut = donut_chart(dmg_pct, sev)
        st.pyplot(fig_donut, use_container_width=True)
        plt.close(fig_donut)
 
    with col_s:
        c = sev_c["color"]
        st.markdown(f"""
        <div class="sev-panel">
          <div class="sev-eyebrow">Road Condition Assessment</div>
          <div class="sev-big {sev}">{sev}</div>
          <hr class="sev-hr">
          <table class="sev-table">
            <tr><td>Repair Priority</td>
                <td style="color:{c};">{sev_c['priority']}</td></tr>
            <tr><td>Action Timeline</td>
                <td style="color:{c};">{sev_c['timeline']}</td></tr>
            <tr><td>Estimated Cost (INR)</td>
                <td style="color:#e8f2ff;">{sev_c['cost']}</td></tr>
            <tr><td>Damage Coverage</td>
                <td style="color:#e8f2ff;">{dmg_pct:.2f}%</td></tr>
            <tr><td>Total Detections</td>
                <td style="color:#e8f2ff;">{total_det}</td></tr>
            <tr><td>Unique Damage Types</td>
                <td style="color:#e8f2ff;">{len(counts)}</td></tr>
            <tr><td>Image Resolution</td>
                <td style="color:#e8f2ff;">{W} × {H} px</td></tr>
            <tr><td>Inference Time</td>
                <td style="color:#e8f2ff;">{elapsed:.3f}s</td></tr>
          </table>
        </div>
        """, unsafe_allow_html=True)
 
    st.markdown(
        '<div class="sec">Decision Support — Repair Recommendations</div>',
        unsafe_allow_html=True,
    )
    for i, rec in enumerate(RECS[sev], 1):
        st.markdown(f"""
        <div class="rec-item {sev}">
          <span class="rec-num">{i:02d}</span>
          <span>{rec}</span>
        </div>
        """, unsafe_allow_html=True)
 
    if counts:
        st.markdown(
            '<div class="sec">Statistical Summary Table</div>', unsafe_allow_html=True
        )
        rows = []
        for cls, cnt in sorted(counts.items(), key=lambda x: -x[1]):
            cv = confs.get(cls, [])
            rows.append({
                "Damage Class":  cls,
                "Count":         cnt,
                "Share (%)":     f"{cnt / total_det * 100:.1f}",
                "Min Conf (%)":  f"{min(cv) * 100:.1f}" if cv else "—",
                "Max Conf (%)":  f"{max(cv) * 100:.1f}" if cv else "—",
                "Avg Conf (%)":  f"{safe_mean(cv) * 100:.1f}",
                "Std Dev (%)":   f"{safe_std(cv) * 100:.1f}" if len(cv) > 1 else "—",
                "Risk Level":    CLASS_META.get(cls, {}).get("risk", "—"),
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
 
    with st.expander("📋 Full Detection Log — All Bounding Boxes"):
        if dets:
            log = []
            for i, d in enumerate(dets, 1):
                log.append({
                    "#":           i,
                    "Class":       d["class"],
                    "Conf (%)":    f"{d['conf'] * 100:.1f}",
                    "X1 (px)":     f"{d['x1']:.0f}",
                    "Y1 (px)":     f"{d['y1']:.0f}",
                    "X2 (px)":     f"{d['x2']:.0f}",
                    "Y2 (px)":     f"{d['y2']:.0f}",
                    "Width (px)":  f"{d['x2'] - d['x1']:.0f}",
                    "Height (px)": f"{d['y2'] - d['y1']:.0f}",
                    "Area (px²)":  f"{d['area']:.0f}",
                })
            st.dataframe(pd.DataFrame(log), hide_index=True, use_container_width=True)
        else:
            st.info("No detections to display.")
 
    lat_str = (latitude or "").strip()
    lon_str = (longitude or "").strip()
 
    if lat_str and lon_str:
        st.markdown(
            '<div class="sec">Geospatial — Damage Location</div>',
            unsafe_allow_html=True,
        )
        try:
            lat_f = float(lat_str)
            lon_f = float(lon_str)
 
            if not (-90 <= lat_f <= 90) or not (-180 <= lon_f <= 180):
                raise ValueError("Coordinates out of valid range.")
 
            safe_road = _html.escape(road_name or "Inspection Site")
 
            try:
                import folium
                from streamlit_folium import st_folium
 
                m = folium.Map(
                    location=[lat_f, lon_f],
                    zoom_start=16,
                    tiles="CartoDB dark_matter",
                )
                folium.CircleMarker(
                    [lat_f, lon_f], radius=30,
                    color=sev_c["color"], fill=True,
                    fill_color=sev_c["color"], fill_opacity=0.12, weight=1,
                ).add_to(m)
                folium.CircleMarker(
                    [lat_f, lon_f], radius=12,
                    color=sev_c["color"], fill=True,
                    fill_color=sev_c["color"], fill_opacity=0.55, weight=2.5,
                    popup=folium.Popup(
                        f"""
                        <div style='font-family:monospace;font-size:12px;min-width:220px;'>
                          <b style='font-size:14px;'>{safe_road}</b><br><hr>
                          <b>Severity:</b> {sev}<br>
                          <b>Damage Area:</b> {dmg_pct:.1f}%<br>
                          <b>Detections:</b> {total_det}<br>
                          <b>Priority:</b> {sev_c['priority']}<br>
                          <b>Inspector:</b> {_html.escape(inspector or '—')}<br><hr>
                          <b>Lat:</b> {lat_f:.5f}° &nbsp; <b>Lon:</b> {lon_f:.5f}°
                        </div>
                        """,
                        max_width=280,
                    ),
                    tooltip=f"🚧 {sev} · {total_det} detections · {dmg_pct:.1f}% damaged",
                ).add_to(m)
                folium.Marker(
                    [lat_f, lon_f],
                    icon=folium.DivIcon(
                        html='<div style="font-size:1.3rem;margin-top:-10px;margin-left:-6px;">🚧</div>'
                    ),
                ).add_to(m)
                st_folium(m, width="100%", height=440)
 
            except ImportError:
                map_df = pd.DataFrame({"lat": [lat_f], "lon": [lon_f]})
                st.map(map_df, zoom=14)
                st.caption(
                    "Install `folium` and `streamlit-folium` for the full interactive dark map."
                )
 
            st.caption(
                f"📍 {safe_road} — "
                f"Lat {lat_f:.5f}°, Lon {lon_f:.5f}° · "
                f"Severity: {sev} · Inspector: {inspector or '—'}"
            )
 
        except ValueError as e:
            st.error(
                f"❌ Invalid GPS coordinates: {e} "
                "Enter valid decimal numbers, e.g. Lat 13.0827, Lon 80.2707."
            )
 
    st.markdown(
        '<div class="sec">Export &amp; Report Generation</div>', unsafe_allow_html=True
    )
 
    meta = {
        "ts": ts, "conf": conf_thresh, "iou": iou_thresh,
        "road": road_name, "lat": lat_str, "lon": lon_str,
        "inspector": inspector, "ward": ward_no,
    }
 
    report_txt = make_report(meta, counts, confs, dmg_pct, sev, total_det)
 
    json_data = numpy_to_python({
        **meta,
        "model":              "YOLOv8_Small_RDD.pt",
        "dataset":            "CRDDC2022 Japan+India",
        "inference_method":   "letterbox-native (no manual resize), pixel-mask damage area",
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
        "avg_conf_per_class": {
            k: round(safe_mean(v) * 100, 1) for k, v in confs.items()
        },
        "recommendations":    RECS[sev],
        "detections":         dets,
    })
 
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
    classes_html = "".join([
        f'<div class="class-pill">'
        f'<div class="dot2" style="background:{m["color"]};"></div>'
        f'<span>{cls.upper()}</span>'
        f'</div>'
        for cls, m in CLASS_META.items()
    ])
    st.markdown(f"""
    <div class="empty-state">
      <div class="empty-icon">📷</div>
      <div class="empty-title">UPLOAD A ROAD IMAGE</div>
      <div class="empty-sub">
        Supports JPG · JPEG · PNG · BMP · Any aspect ratio<br>
        Configure detection parameters in the sidebar →
      </div>
      <div style="display:flex;justify-content:center;flex-wrap:wrap;margin-top:2.5rem;">
        {classes_html}
      </div>
    </div>
    """, unsafe_allow_html=True)
 