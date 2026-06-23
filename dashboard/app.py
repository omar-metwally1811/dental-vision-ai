"""DentalVision AI — Home / landing page."""
import os
import requests
import streamlit as st

st.set_page_config(
    page_title="DentalVision AI",
    page_icon="🦷",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = os.getenv("API_URL","http://api:8000/api/v1")
FALLBACK = "http://localhost:8000/api/v1"

st.markdown("""
<style>
[data-testid="stAppViewContainer"]{background:#0f1117}
[data-testid="stSidebar"]{background:#161b27;border-right:1px solid #2a2f3e}
.hero{text-align:center;padding:60px 20px 40px}
.hero-title{font-size:3rem;font-weight:800;
    background:linear-gradient(135deg,#38bdf8,#818cf8);
    -webkit-background-clip:text;-webkit-text-fill-color:transparent}
.hero-sub{font-size:1.1rem;color:#64748b;margin-top:8px}
.feature-card{background:#1e2333;border:1px solid #2a2f3e;border-radius:14px;
               padding:24px;text-align:center;height:100%}
.feature-icon{font-size:2.2rem;margin-bottom:10px}
.feature-title{font-weight:700;color:#e2e8f0;font-size:1rem}
.feature-desc{color:#64748b;font-size:.85rem;margin-top:6px;line-height:1.5}
.status-ok{color:#4ade80;font-weight:600}
.status-err{color:#f87171;font-weight:600}
</style>
""", unsafe_allow_html=True)

# ── API status ─────────────────────────────────────────────────────────────
def api_ok():
    for base in [API_URL, FALLBACK]:
        try:
            r = requests.get(base.replace("/api/v1","/health"), timeout=3)
            if r.ok: return True
        except Exception: pass
    return False

healthy = api_ok()

# ── hero ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-title">🦷 DentalVision AI</div>
  <div class="hero-sub">AI-powered dental X-ray analysis · detect caries, bone loss, and 13 other pathologies</div>
</div>
""", unsafe_allow_html=True)

# API status pill
if healthy:
    st.markdown('<p style="text-align:center"><span class="status-ok">● API Online</span></p>', unsafe_allow_html=True)
else:
    st.markdown('<p style="text-align:center"><span class="status-err">● API Offline — run: docker compose up -d</span></p>', unsafe_allow_html=True)

st.divider()

# ── feature cards ──────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
features = [
    ("🔬","New Analysis","Upload a dental X-ray and get instant AI pathology detection with bounding boxes and severity scores."),
    ("🗄️","Database","Browse all patients, analyses, and findings stored live in PostgreSQL. See charts of detection trends."),
    ("📋","History","Look up any patient by ID to see their full analysis history, overlays, and downloadable reports."),
    ("📊","Benchmark","Compare YOLOv11, U-Net, EfficientNet, Mask R-CNN, and ViT across F1, AUC, speed, and memory."),
]
for col, (icon, title, desc) in zip([c1,c2,c3,c4], features):
    col.markdown(f"""
    <div class="feature-card">
      <div class="feature-icon">{icon}</div>
      <div class="feature-title">{title}</div>
      <div class="feature-desc">{desc}</div>
    </div>""", unsafe_allow_html=True)

st.divider()

# ── quick stats ────────────────────────────────────────────────────────────
st.markdown("### 🧬 What This System Detects")
findings = [
    ("🦷","Caries","Enamel, dentin & pulp cavities with depth severity classification"),
    ("🦴","Bone Loss","Millimeter-accurate alveolar bone loss measurement"),
    ("🔴","Periodontal Disease","Mild / moderate / severe classification"),
    ("❌","Missing Teeth","Automatic gap detection with FDI tooth number"),
    ("⚠️","Impacted Wisdom","Third molar impaction detection"),
    ("✅","Implants & Crowns","Existing restorations identified and labeled"),
]
r1, r2 = st.columns(2)
for i, (icon, name, desc) in enumerate(findings):
    col = r1 if i % 2 == 0 else r2
    col.markdown(f"""
    <div style="background:#1e2333;border:1px solid #2a2f3e;border-radius:10px;
                padding:14px 18px;margin-bottom:10px;display:flex;gap:14px;align-items:center">
      <span style="font-size:1.6rem">{icon}</span>
      <div>
        <div style="color:#e2e8f0;font-weight:600;font-size:.9rem">{name}</div>
        <div style="color:#64748b;font-size:.8rem;margin-top:2px">{desc}</div>
      </div>
    </div>""", unsafe_allow_html=True)

st.divider()
st.markdown('<p style="text-align:center;color:#334155;font-size:.75rem">DentalVision AI · Research Preview · Not for clinical use</p>', unsafe_allow_html=True)
