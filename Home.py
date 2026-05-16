"""
RoadScan AI — Home Page
Smart Road Damage Detection & Analysis System
YOLOv8 · CRDDC2022 · Streamlit · Smart City Infrastructure
"""

import streamlit as st

st.set_page_config(
    page_title="RoadScan AI — Smart Road Damage Detection",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ════════════════════════════════════════════════════════════════════════════
# GLOBAL CSS — "TACTICAL GRID" aesthetic: dark mil-spec + neon scan lines
# ════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=DM+Mono:ital,wght@0,300;0,400;0,500;1,300&family=Barlow:wght@300;400;500;600;700;800;900&display=swap');

:root {
  --ink:    #060910;
  --ink1:   #0c1221;
  --ink2:   #111827;
  --ink3:   #1a2540;
  --wire:   #1e304d;
  --wire2:  #253660;
  --neon:   #00c8f0;
  --neon2:  #00f0b4;
  --warn:   #f59e0b;
  --danger: #ef4444;
  --ok:     #22c55e;
  --txt0:   #f0f6ff;
  --txt1:   #9db8d8;
  --txt2:   #4a6080;
  --txt3:   #2a3d58;
  --ff-h:   'Bebas Neue', sans-serif;
  --ff-b:   'Barlow', sans-serif;
  --ff-m:   'DM Mono', monospace;
}

/* BASE */
html, body, [class*="css"] {
  font-family: var(--ff-b) !important;
  background: var(--ink) !important;
  color: var(--txt0) !important;
}
.stApp { background: var(--ink) !important; }
#MainMenu, footer, header { visibility: hidden; }

/* SCANLINE OVERLAY */
.stApp::before {
  content: '';
  position: fixed; inset: 0;
  background: repeating-linear-gradient(
    0deg,
    transparent,
    transparent 2px,
    rgba(0,200,240,.012) 2px,
    rgba(0,200,240,.012) 4px
  );
  pointer-events: none;
  z-index: 9999;
}

/* SIDEBAR */
section[data-testid="stSidebar"] {
  background: var(--ink1) !important;
  border-right: 1px solid var(--wire) !important;
}
section[data-testid="stSidebar"] .stMarkdown { color: var(--txt1); }

/* ── HERO ── */
.hero {
  position: relative;
  background: var(--ink1);
  border: 1px solid var(--wire);
  border-top: 3px solid var(--neon);
  padding: 3rem 3.5rem 2.8rem;
  margin-bottom: 2rem;
  overflow: hidden;
}
.hero::after {
  content: 'AI';
  position: absolute;
  right: 2.5rem; bottom: -1rem;
  font-family: var(--ff-h);
  font-size: 11rem;
  color: rgba(0,200,240,.03);
  line-height: 1;
  pointer-events: none;
  user-select: none;
}
.eyebrow {
  font-family: var(--ff-m);
  font-size: .68rem;
  letter-spacing: .22em;
  color: var(--neon);
  text-transform: uppercase;
  background: rgba(0,200,240,.08);
  border: 1px solid rgba(0,200,240,.18);
  display: inline-block;
  padding: 4px 16px;
  margin-bottom: 1.2rem;
}
.hero-title {
  font-family: var(--ff-h);
  font-size: 5.5rem;
  letter-spacing: .04em;
  line-height: .95;
  margin: 0 0 .6rem;
  background: linear-gradient(105deg, var(--txt0) 40%, var(--neon) 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}
.hero-sub {
  font-family: var(--ff-m);
  font-size: .82rem;
  color: var(--txt2);
  letter-spacing: .14em;
  margin-bottom: 2rem;
}
.kv-row { display: flex; gap: 3rem; flex-wrap: wrap; }
.kv { border-left: 2px solid var(--neon); padding-left: .9rem; }
.kv-val { font-family: var(--ff-h); font-size: 1.7rem; color: var(--neon); letter-spacing: .04em; }
.kv-lbl { font-family: var(--ff-m); font-size: .62rem; color: var(--txt2); letter-spacing: .16em; text-transform: uppercase; margin-top: .1rem; }

/* ── SECTION DIVIDER ── */
.divider {
  display: flex; align-items: center; gap: 1rem;
  margin: 2.5rem 0 1.4rem;
  font-family: var(--ff-m);
  font-size: .68rem;
  letter-spacing: .22em;
  color: var(--txt3);
  text-transform: uppercase;
}
.divider::before { content: ''; width: 3px; height: 14px; background: var(--neon); flex-shrink: 0; }
.divider::after  { content: ''; flex: 1; height: 1px; background: var(--wire); }

/* ── CLASS CARDS ── */
.cls-grid {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 1px;
  background: var(--wire);
  border: 1px solid var(--wire);
  margin-bottom: 2rem;
}
.cls-card {
  background: var(--ink1);
  padding: 1.6rem 1.4rem;
  position: relative;
  overflow: hidden;
}
.cls-card::before {
  content: '';
  position: absolute;
  top: 0; left: 0; right: 0;
  height: 3px;
}
.cls-card.c0::before { background: var(--neon); }
.cls-card.c1::before { background: var(--warn); }
.cls-card.c2::before { background: var(--danger); }
.cls-card.c3::before { background: #a78bfa; }
.cls-id {
  font-family: var(--ff-m);
  font-size: .62rem;
  color: var(--txt3);
  letter-spacing: .18em;
  margin-bottom: .5rem;
}
.cls-name {
  font-family: var(--ff-h);
  font-size: 1.5rem;
  letter-spacing: .04em;
  margin-bottom: .5rem;
  line-height: 1.1;
}
.cls-card.c0 .cls-name { color: var(--neon); }
.cls-card.c1 .cls-name { color: var(--warn); }
.cls-card.c2 .cls-name { color: var(--danger); }
.cls-card.c3 .cls-name { color: #a78bfa; }
.cls-desc {
  font-size: .82rem;
  color: var(--txt1);
  line-height: 1.6;
}
.cls-risk {
  display: inline-block;
  font-family: var(--ff-m);
  font-size: .58rem;
  letter-spacing: .15em;
  padding: 2px 8px;
  margin-top: .8rem;
  border-radius: 1px;
}
.risk-MED  { background: rgba(245,158,11,.12); color: var(--warn); border: 1px solid rgba(245,158,11,.25); }
.risk-HIGH { background: rgba(239,68,68,.12);  color: var(--danger); border: 1px solid rgba(239,68,68,.25); }

/* ── FEATURE GRID ── */
.feat-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 1rem;
  margin-bottom: 2rem;
}
.feat {
  background: var(--ink1);
  border: 1px solid var(--wire);
  padding: 1.4rem 1.5rem;
}
.feat-icon { font-size: 1.6rem; margin-bottom: .7rem; display: block; }
.feat-title {
  font-family: var(--ff-h);
  font-size: 1.2rem;
  letter-spacing: .04em;
  color: var(--txt0);
  margin-bottom: .35rem;
}
.feat-body { font-size: .85rem; color: var(--txt1); line-height: 1.65; }

/* ── PIPELINE ── */
.pipe {
  display: flex;
  align-items: stretch;
  gap: 0;
  margin: 1rem 0 2rem;
  flex-wrap: wrap;
  border: 1px solid var(--wire);
}
.pipe-step {
  flex: 1;
  min-width: 100px;
  background: var(--ink1);
  border-right: 1px solid var(--wire);
  padding: 1rem .9rem;
  text-align: center;
}
.pipe-step:last-child { border-right: none; }
.pipe-num {
  font-family: var(--ff-m);
  font-size: .6rem;
  color: var(--neon);
  letter-spacing: .15em;
  display: block;
  margin-bottom: .3rem;
}
.pipe-label {
  font-family: var(--ff-h);
  font-size: .95rem;
  color: var(--txt0);
  letter-spacing: .04em;
  display: block;
}
.pipe-sub {
  font-family: var(--ff-m);
  font-size: .58rem;
  color: var(--txt3);
  letter-spacing: .1em;
  display: block;
  margin-top: .2rem;
}

/* ── SEV LEGEND ── */
.sev-legend {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 1px;
  background: var(--wire);
  border: 1px solid var(--wire);
  margin-bottom: 2rem;
}
.sev-item {
  background: var(--ink1);
  padding: 1.3rem 1.5rem;
}
.sev-level {
  font-family: var(--ff-h);
  font-size: 2rem;
  letter-spacing: .06em;
  margin-bottom: .3rem;
}
.sev-item.low  .sev-level { color: var(--ok); }
.sev-item.med  .sev-level { color: var(--warn); }
.sev-item.high .sev-level { color: var(--danger); }
.sev-item .sev-cond { font-family: var(--ff-m); font-size: .68rem; color: var(--txt2); letter-spacing: .12em; }
.sev-item .sev-action { font-size: .85rem; color: var(--txt1); margin-top: .4rem; }

/* ── NAV CARDS ── */
.nav-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 1rem;
  margin-top: 1.5rem;
}
.nav-card {
  background: var(--ink1);
  border: 1px solid var(--wire);
  border-left: 4px solid var(--neon);
  padding: 1.5rem 1.8rem;
}
.nav-card.v { border-left-color: var(--warn); }
.nav-icon { font-size: 1.8rem; margin-bottom: .5rem; }
.nav-title { font-family: var(--ff-h); font-size: 1.4rem; letter-spacing: .04em; margin-bottom: .3rem; }
.nav-desc { font-size: .87rem; color: var(--txt1); line-height: 1.6; }

/* ── FOOTER ── */
.site-footer {
  margin-top: 4rem;
  padding: 1.5rem 0 .5rem;
  border-top: 1px solid var(--wire);
  font-family: var(--ff-m);
  font-size: .65rem;
  color: var(--txt3);
  letter-spacing: .14em;
  text-align: center;
}
</style>
""", unsafe_allow_html=True)

# ── HERO ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="eyebrow">🛣️ Smart City Infrastructure · AI-Powered Inspection · Final Year Project</div>
  <div class="hero-title">ROADSCAN<br>AI</div>
  <div class="hero-sub">DEEP LEARNING ROAD DAMAGE DETECTION &amp; SEVERITY ANALYSIS SYSTEM · YOLOv8 ARCHITECTURE</div>
  <div class="kv-row">
    <div class="kv"><div class="kv-val">YOLOv8s</div><div class="kv-lbl">Architecture</div></div>
    <div class="kv"><div class="kv-val">4</div><div class="kv-lbl">Damage Classes</div></div>
    <div class="kv"><div class="kv-val">CRDDC2022</div><div class="kv-lbl">Training Dataset</div></div>
    <div class="kv"><div class="kv-val">Real-Time</div><div class="kv-lbl">Inference</div></div>
    <div class="kv"><div class="kv-val">Smart City</div><div class="kv-lbl">Ready</div></div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── DAMAGE CLASSES ────────────────────────────────────────────────────────────
st.markdown('<div class="divider">Detectable Road Damage Classes</div>', unsafe_allow_html=True)
st.markdown("""
<div class="cls-grid">
  <div class="cls-card c0">
    <div class="cls-id">CLASS 00 · ID:0</div>
    <div class="cls-name">LONGITUDINAL<br>CRACK</div>
    <div class="cls-desc">Linear cracks running parallel to the road centerline. Caused by poor joint construction, pavement shrinkage, or fatigue from heavy axle loads.</div>
    <div class="cls-risk risk-MED">MEDIUM RISK</div>
  </div>
  <div class="cls-card c1">
    <div class="cls-id">CLASS 01 · ID:1</div>
    <div class="cls-name">TRANSVERSE<br>CRACK</div>
    <div class="cls-desc">Linear cracks perpendicular to the road centerline. Typically caused by thermal contraction, poor construction joints, or reflective cracking.</div>
    <div class="cls-risk risk-MED">MEDIUM RISK</div>
  </div>
  <div class="cls-card c2">
    <div class="cls-id">CLASS 02 · ID:2</div>
    <div class="cls-name">ALLIGATOR<br>CRACK</div>
    <div class="cls-desc">Interconnected cracks forming an alligator-skin pattern. Indicates structural fatigue failure from repeated traffic loading. Requires urgent attention.</div>
    <div class="cls-risk risk-HIGH">HIGH RISK</div>
  </div>
  <div class="cls-card c3">
    <div class="cls-id">CLASS 03 · ID:3</div>
    <div class="cls-name">POTHOLE</div>
    <div class="cls-desc">Bowl-shaped holes in the pavement surface. Caused by water infiltration and traffic wear. A critical safety hazard requiring immediate repair.</div>
    <div class="cls-risk risk-HIGH">HIGH RISK</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── SYSTEM FEATURES ──────────────────────────────────────────────────────────
st.markdown('<div class="divider">System Capabilities</div>', unsafe_allow_html=True)
st.markdown("""
<div class="feat-grid">
  <div class="feat">
    <span class="feat-icon">🔍</span>
    <div class="feat-title">Multi-Class Detection</div>
    <div class="feat-body">YOLOv8s trained on CRDDC2022 Japan &amp; India data detects all 4 damage classes with high mAP. Confidence and IoU thresholds are fully configurable.</div>
  </div>
  <div class="feat">
    <span class="feat-icon">📐</span>
    <div class="feat-title">Damage Area Estimation</div>
    <div class="feat-body">Bounding box pixel area summation computes precise damage coverage percentage relative to total road surface area in each image.</div>
  </div>
  <div class="feat">
    <span class="feat-icon">⚠️</span>
    <div class="feat-title">3-Tier Severity Scoring</div>
    <div class="feat-body">Automated Low / Medium / High classification based on damage area percentage with corresponding repair priority and estimated cost (INR).</div>
  </div>
  <div class="feat">
    <span class="feat-icon">🗺️</span>
    <div class="feat-title">Geospatial Mapping</div>
    <div class="feat-body">GPS coordinate input with interactive Folium dark-style map. Severity-colored markers and popup info for smart city GIS integration.</div>
  </div>
  <div class="feat">
    <span class="feat-icon">📊</span>
    <div class="feat-title">Advanced Analytics</div>
    <div class="feat-body">Per-class count, confidence distribution, area share, damage heatmap overlay, detection log table, and side-by-side chart comparisons.</div>
  </div>
  <div class="feat">
    <span class="feat-icon">📄</span>
    <div class="feat-title">Report &amp; Data Export</div>
    <div class="feat-body">One-click export of full inspection report (.txt), structured JSON data, and annotated image. Suitable for municipal records and GIS databases.</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── ANALYSIS PIPELINE ────────────────────────────────────────────────────────
st.markdown('<div class="divider">Analysis Pipeline</div>', unsafe_allow_html=True)
st.markdown("""
<div class="pipe">
  <div class="pipe-step"><span class="pipe-num">01</span><span class="pipe-label">INPUT</span><span class="pipe-sub">Image Upload</span></div>
  <div class="pipe-step"><span class="pipe-num">02</span><span class="pipe-label">PREPROCESS</span><span class="pipe-sub">640×640 Resize</span></div>
  <div class="pipe-step"><span class="pipe-num">03</span><span class="pipe-label">INFERENCE</span><span class="pipe-sub">YOLOv8s Forward Pass</span></div>
  <div class="pipe-step"><span class="pipe-num">04</span><span class="pipe-label">NMS</span><span class="pipe-sub">Box Suppression</span></div>
  <div class="pipe-step"><span class="pipe-num">05</span><span class="pipe-label">AREA CALC</span><span class="pipe-sub">% Coverage</span></div>
  <div class="pipe-step"><span class="pipe-num">06</span><span class="pipe-label">SEVERITY</span><span class="pipe-sub">L / M / H Score</span></div>
  <div class="pipe-step"><span class="pipe-num">07</span><span class="pipe-label">GPS MAP</span><span class="pipe-sub">Folium Render</span></div>
  <div class="pipe-step"><span class="pipe-num">08</span><span class="pipe-label">EXPORT</span><span class="pipe-sub">Report + JSON</span></div>
</div>
""", unsafe_allow_html=True)

# ── SEVERITY LEGEND ────────────────────────────────────────────────────────────
st.markdown('<div class="divider">Severity Classification Criteria</div>', unsafe_allow_html=True)
st.markdown("""
<div class="sev-legend">
  <div class="sev-item low">
    <div class="sev-level">LOW</div>
    <div class="sev-cond">DAMAGE AREA ≤ 10%</div>
    <div class="sev-action">Scheduled maintenance within 6 months. Preventive sealant and crack filling recommended.</div>
  </div>
  <div class="sev-item med">
    <div class="sev-level">MEDIUM</div>
    <div class="sev-cond">DAMAGE AREA 10–20%</div>
    <div class="sev-action">Priority repair within 30 days. Hot-mix asphalt patching and crack sealing required.</div>
  </div>
  <div class="sev-item high">
    <div class="sev-level">HIGH</div>
    <div class="sev-cond">DAMAGE AREA &gt; 20%</div>
    <div class="sev-action">Emergency intervention. Road closure advisory, full resurfacing, and PWD notification needed.</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── NAV ──────────────────────────────────────────────────────────────────────
st.markdown('<div class="divider">Select Mode — Use Sidebar to Navigate</div>', unsafe_allow_html=True)
st.markdown("""
<div class="nav-grid">
  <div class="nav-card">
    <div class="nav-icon">📷</div>
    <div class="nav-title">Image Detection &amp; Analysis</div>
    <div class="nav-desc">Upload any road photograph for complete analysis: bounding box detection, damage heatmap, severity scoring, GPS map, and 3-format report download.</div>
  </div>
  <div class="nav-card v">
    <div class="nav-icon">🎥</div>
    <div class="nav-title">Video Detection</div>
    <div class="nav-desc">Upload road survey MP4 videos for frame-by-frame YOLOv8 inference. Live preview during processing with annotated video download.</div>
  </div>
</div>
""", unsafe_allow_html=True)

with st.expander("ℹ️ Model & Dataset Information"):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        **Model File**  
        `YOLOv8_Small_RDD.pt`  
        YOLOv8s — 86 MB  
        """)
    with c2:
        st.markdown("""
        **Training Data**  
        CRDDC2022 — Japan + India  
        ~14,000 labelled images  
        """)
    with c3:
        st.markdown("""
        **Framework**  
        Ultralytics YOLOv8  
        Streamlit 1.28+  
        """)

st.markdown("""
<div class="site-footer">
  ROADSCAN AI · YOLOV8S · CRDDC2022 · STREAMLIT · SMART CITY INFRASTRUCTURE MONITORING<br>
  MODEL: YOLOv8_Small_RDD.pt (Japan + India) · FINAL YEAR PROJECT
</div>
""", unsafe_allow_html=True)
