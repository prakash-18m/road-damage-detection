"""
RoadScan AI — Video Detection Page
Frame-by-frame YOLOv8s inference on road survey videos.
"""

import os
import logging
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO

from sample_utils.download import download_file

st.set_page_config(
    page_title="RoadScan AI — Video Detection",
    page_icon="🎥",
    layout="wide",
    initial_sidebar_state="expanded",
)

HERE             = Path(__file__).parent
ROOT             = HERE.parent
MODEL_URL        = "https://github.com/oracl4/RoadDamageDetection/raw/main/models/YOLOv8_Small_RDD.pt"
MODEL_LOCAL_PATH = ROOT / "models" / "YOLOv8_Small_RDD.pt"
TEMP_DIR         = ROOT / "temp"
TEMP_IN          = str(TEMP_DIR / "video_input.mp4")
TEMP_OUT         = str(TEMP_DIR / "video_infer.mp4")
logger           = logging.getLogger(__name__)

# ════════════════════════════════════════════════════════════════════════════
# CSS — same Tactical Grid theme
# ════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=DM+Mono:ital,wght@0,300;0,400;0,500;1,300&family=Barlow:wght@300;400;500;600;700;800;900&display=swap');
:root {
  --ink:#060910;--ink1:#0c1221;--ink2:#111827;--ink3:#1a2540;
  --wire:#1e304d;--wire2:#253660;
  --neon:#00c8f0;--warn:#f59e0b;--danger:#ef4444;--ok:#22c55e;
  --txt0:#f0f6ff;--txt1:#9db8d8;--txt2:#4a6080;--txt3:#2a3d58;
  --ff-h:'Bebas Neue',sans-serif;--ff-b:'Barlow',sans-serif;--ff-m:'DM Mono',monospace;
}
html,body,[class*="css"]{font-family:var(--ff-b)!important;background:var(--ink)!important;color:var(--txt0)!important;}
.stApp{background:var(--ink)!important;}#MainMenu,footer,header{visibility:hidden;}
.stApp::before{content:'';position:fixed;inset:0;background:repeating-linear-gradient(0deg,transparent,transparent 2px,rgba(0,200,240,.01) 2px,rgba(0,200,240,.01) 4px);pointer-events:none;z-index:9999;}
section[data-testid="stSidebar"]{background:var(--ink1)!important;border-right:1px solid var(--wire)!important;}

.pg-header{background:var(--ink1);border:1px solid var(--wire);border-top:3px solid var(--warn);padding:1.8rem 2.4rem;margin-bottom:1.5rem;position:relative;overflow:hidden;}
.pg-header::after{content:'VID';position:absolute;right:1.5rem;bottom:-.8rem;font-family:var(--ff-h);font-size:6rem;color:rgba(245,158,11,.04);pointer-events:none;}
.pg-header h1{font-family:var(--ff-h);font-size:2.2rem;letter-spacing:.06em;margin:0 0 .2rem;color:var(--txt0);}
.pg-header p{font-family:var(--ff-m);font-size:.7rem;color:var(--txt2);letter-spacing:.14em;margin:0;}
.sec{display:flex;align-items:center;gap:.9rem;margin:2rem 0 1rem;font-family:var(--ff-m);font-size:.66rem;letter-spacing:.22em;color:var(--txt3);text-transform:uppercase;}
.sec::before{content:'';width:3px;height:13px;background:var(--warn);flex-shrink:0;}
.sec::after{content:'';flex:1;height:1px;background:var(--wire);}
.stat-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:1px;background:var(--wire);border:1px solid var(--wire);margin:1rem 0 1.5rem;}
.stat{background:var(--ink1);padding:1rem 1.2rem;}
.stat .lbl{font-family:var(--ff-m);font-size:.6rem;letter-spacing:.18em;color:var(--txt3);text-transform:uppercase;}
.stat .val{font-family:var(--ff-h);font-size:1.9rem;color:var(--warn);letter-spacing:.04em;margin:.1rem 0;}
.stat .sub{font-size:.75rem;color:var(--txt2);}
.dmg-row{display:flex;align-items:center;gap:.7rem;background:var(--ink1);border:1px solid var(--wire);border-bottom:none;padding:.6rem 1.1rem;font-family:var(--ff-m);font-size:.78rem;}
.dmg-row:last-of-type{border-bottom:1px solid var(--wire);}
.dot{width:8px;height:8px;border-radius:50%;flex-shrink:0;}
.dmg-label{flex:1;color:var(--txt0);letter-spacing:.04em;}
.dmg-pct{color:var(--txt3);font-size:.7rem;}
.dmg-badge{font-family:var(--ff-m);font-size:.72rem;padding:2px 10px;min-width:30px;text-align:center;}
.prog-track{height:3px;background:var(--ink3);margin-bottom:.3rem;}
.prog-bar{height:3px;}
.stDownloadButton>button,.stButton>button{background:var(--warn)!important;color:#060910!important;font-family:var(--ff-h)!important;font-size:1rem!important;letter-spacing:.08em!important;border:none!important;border-radius:1px!important;text-transform:uppercase!important;}
[data-testid="stFileUploader"]{background:var(--ink1);border:2px dashed var(--wire2);border-radius:2px;}
.stSelectbox div[data-baseweb="select"]>div,.stTextInput input{background:var(--ink2)!important;border-color:var(--wire)!important;color:var(--txt0)!important;font-family:var(--ff-m)!important;}
</style>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ════════════════════════════════════════════════════════════════════════════
CLASSES = ["Longitudinal Crack", "Transverse Crack", "Alligator Crack", "Potholes"]
CLASS_COLORS = {
    "Longitudinal Crack": "#00c8f0",
    "Transverse Crack":   "#f59e0b",
    "Alligator Crack":    "#ef4444",
    "Potholes":           "#a78bfa",
}

# ════════════════════════════════════════════════════════════════════════════
# MODEL
# ════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def load_model(path):
    return YOLO(str(path))

with st.spinner("Loading YOLOv8 model…"):
    download_file(MODEL_URL, MODEL_LOCAL_PATH, expected_size=89569358)
    net = load_model(MODEL_LOCAL_PATH)

TEMP_DIR.mkdir(parents=True, exist_ok=True)

if "vid_running" not in st.session_state:
    st.session_state.vid_running = False

# ════════════════════════════════════════════════════════════════════════════
# PAGE HEADER
# ════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="pg-header">
  <h1>🎥 VIDEO DETECTION</h1>
  <p>UPLOAD ROAD SURVEY VIDEO · FRAME-BY-FRAME YOLOV8s INFERENCE · ANNOTATED OUTPUT · DOWNLOAD</p>
</div>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## ⚙️ Video Settings")
    conf_vid = st.slider("Confidence Threshold", 0.0, 1.0, 0.45, 0.05,
        disabled=st.session_state.vid_running,
        help="Detection confidence threshold applied to each frame.")
    live_preview = st.checkbox("Live Frame Preview", True,
        disabled=st.session_state.vid_running,
        help="Show each frame during processing (slightly slower).")
    st.markdown("---")
    st.markdown("""
    **ℹ️ Notes**
    - Max 1 GB · MP4 only
    - Processing scales with video length
    - Annotated output uses mp4v codec
    - Live preview adds ~10% overhead
    """)

# ════════════════════════════════════════════════════════════════════════════
# HELPERS
# ════════════════════════════════════════════════════════════════════════════
def write_bytes(path, bytesio):
    with open(path, "wb") as f:
        f.write(bytesio.getbuffer())


def process_video(video_bytes, conf, preview):
    write_bytes(TEMP_IN, video_bytes)
    cap = cv2.VideoCapture(TEMP_IN)

    if not cap.isOpened():
        st.error("Could not open video file.")
        return None

    W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps   = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur   = total / fps

    # Show video info
    st.markdown('<div class="sec">Video Information</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="stat-grid">
      <div class="stat"><div class="lbl">Resolution</div><div class="val">{W}×{H}</div></div>
      <div class="stat"><div class="lbl">Frame Rate</div><div class="val">{fps:.1f}</div><div class="sub">FPS</div></div>
      <div class="stat"><div class="lbl">Total Frames</div><div class="val">{total}</div></div>
      <div class="stat"><div class="lbl">Duration</div><div class="val">{int(dur//60)}:{int(dur%60):02d}</div></div>
    </div>
    """, unsafe_allow_html=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(TEMP_OUT, fourcc, fps, (W, H))
    bar    = st.progress(0, text="Running inference…")
    holder = st.empty() if preview else None

    all_counts = defaultdict(int)
    frame_n    = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized  = cv2.resize(rgb, (640, 640), interpolation=cv2.INTER_AREA)
        results  = net.predict(resized, conf=conf, verbose=False)

        for r in results:
            for box in r.boxes.cpu().numpy():
                cls = int(box.cls)
                if cls < len(CLASSES):
                    all_counts[CLASSES[cls]] += 1

        ann    = results[0].plot(line_width=2)
        out_f  = cv2.resize(ann, (W, H), interpolation=cv2.INTER_AREA)
        writer.write(cv2.cvtColor(out_f, cv2.COLOR_RGB2BGR))

        if preview and holder:
            holder.image(out_f, use_column_width=True,
                         caption=f"Frame {frame_n + 1} / {total}")

        frame_n += 1
        bar.progress(frame_n / total,
                     text=f"Processing frame {frame_n}/{total} — {frame_n/fps:.1f}s elapsed")

    cap.release()
    writer.release()
    bar.empty()
    if holder:
        holder.empty()

    return all_counts, frame_n, fps


# ════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="sec">Upload Road Survey Video</div>', unsafe_allow_html=True)
video_file = st.file_uploader(
    "Upload video file",
    type=["mp4"],
    disabled=st.session_state.vid_running,
    label_visibility="collapsed",
)
st.caption("MP4 format · Maximum 1 GB · Frame-by-frame YOLOv8s detection")

if video_file and not st.session_state.vid_running:
    if st.button("▶ Process Video", use_container_width=True):
        st.session_state.vid_running = True
        st.rerun()

if st.session_state.vid_running and video_file:
    st.warning(f"⚙️ Processing: **{video_file.name}** — do not navigate away…")
    result = process_video(video_file, conf_vid, live_preview)

    if result:
        all_counts, frames_done, fps = result
        total_det = sum(all_counts.values())

        st.markdown('<div class="sec">Processing Summary</div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="stat-grid">
          <div class="stat"><div class="lbl">Frames Processed</div><div class="val">{frames_done}</div></div>
          <div class="stat"><div class="lbl">Total Detections</div><div class="val">{total_det}</div></div>
          <div class="stat"><div class="lbl">Avg / Frame</div><div class="val">{total_det/max(frames_done,1):.1f}</div></div>
          <div class="stat"><div class="lbl">Classes Found</div><div class="val">{len(all_counts)}</div></div>
        </div>
        """, unsafe_allow_html=True)

        if all_counts:
            st.markdown('<div class="sec">Damage Detections Across All Frames</div>', unsafe_allow_html=True)
            for cls, cnt in sorted(all_counts.items(), key=lambda x: -x[1]):
                color = CLASS_COLORS.get(cls, "#9db8d8")
                share = cnt / total_det * 100 if total_det else 0
                st.markdown(f"""
                <div class="dmg-row">
                  <div class="dot" style="background:{color};"></div>
                  <div class="dmg-label">{cls.upper()}</div>
                  <div class="dmg-pct">{share:.1f}% of total</div>
                  <div class="dmg-badge" style="background:{color}20;color:{color};border:1px solid {color}40;">{cnt}</div>
                </div>
                <div class="prog-track">
                  <div class="prog-bar" style="width:{share:.0f}%;background:{color};"></div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown('<div class="sec">Download Output</div>', unsafe_allow_html=True)
        dc1, dc2 = st.columns(2)
        with dc1:
            with open(TEMP_OUT, "rb") as f:
                st.download_button(
                    "📥 Download Annotated Video (.mp4)",
                    data=f,
                    file_name=f"RoadScan_{video_file.name}",
                    mime="video/mp4",
                    use_container_width=True,
                )
        with dc2:
            if st.button("🔄 Process Another Video", use_container_width=True):
                st.session_state.vid_running = False
                st.rerun()

        st.success("✅ Video processing complete. Download your annotated output above.")
        st.session_state.vid_running = False

elif not video_file:
    st.markdown("""
    <div style="text-align:center;padding:4rem 2rem;">
      <div style="font-size:4rem;margin-bottom:1.2rem;">🎥</div>
      <div style="font-family:'Bebas Neue',sans-serif;font-size:2.8rem;letter-spacing:.06em;
                  background:linear-gradient(105deg,#9db8d8 40%,#f59e0b);
                  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                  margin-bottom:.5rem;">
        UPLOAD A SURVEY VIDEO
      </div>
      <div style="font-family:'DM Mono',monospace;font-size:.78rem;color:#2a3d58;letter-spacing:.1em;">
        MP4 format · Up to 1 GB<br>
        Frame-by-frame YOLOv8s detection with live preview
      </div>
    </div>
    """, unsafe_allow_html=True)
