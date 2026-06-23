"""Analysis page — upload X-ray and run AI detection."""
import base64, io, json, os
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from PIL import Image
from sqlalchemy import create_engine, text

DB_URL   = os.getenv("DATABASE_URL","postgresql://dental:dental123@db:5432/dentalvision")
FALLBACK_DB = "postgresql://dental:dental123@localhost:5432/dentalvision"

@st.cache_resource
def get_engine():
    for url in [DB_URL, FALLBACK_DB]:
        try:
            eng = create_engine(url, pool_pre_ping=True)
            with eng.connect(): return eng
        except Exception: pass
    return None

def patient_exists(name: str):
    eng = get_engine()
    if not eng or not name.strip(): return False
    normalized = " ".join(name.strip().split()).lower()
    try:
        with eng.connect() as c:
            row = c.execute(text(
                "SELECT patient_code FROM patients WHERE LOWER(patient_code)=:n"
            ), {"n": normalized}).fetchone()
        return row is not None
    except Exception:
        return False

st.set_page_config(page_title="Analysis · DentalVision AI", page_icon="🔬", layout="wide")

API_URL = os.getenv("API_URL", "http://api:8000/api/v1")
FALLBACK = "http://localhost:8000/api/v1"

st.markdown("""
<style>
[data-testid="stAppViewContainer"]{background:#0f1117}
[data-testid="stSidebar"]{background:#161b27;border-right:1px solid #2a2f3e}
.card{background:#1e2333;border:1px solid #2a2f3e;border-radius:12px;padding:18px 22px;text-align:center;margin-bottom:12px}
.card-value{font-size:2rem;font-weight:700;color:#38bdf8}
.card-label{font-size:0.78rem;color:#94a3b8;text-transform:uppercase;letter-spacing:.08em;margin-top:4px}
.badge{display:inline-block;padding:3px 10px;border-radius:99px;font-size:.72rem;font-weight:600}
.badge-mild{background:#1a3a1e;color:#4ade80}
.badge-moderate{background:#3a2a10;color:#fb923c}
.badge-severe{background:#3a1212;color:#f87171}
.badge-detected{background:#1a2a3a;color:#60a5fa}
.demo-banner{background:linear-gradient(90deg,#1a2744,#1e1a44);border:1px solid #3b3f8c;border-radius:10px;padding:12px 18px;margin-bottom:16px;color:#a5b4fc;font-size:.85rem}
</style>
""", unsafe_allow_html=True)

def call_api(endpoint, **kwargs):
    last = None
    for base in [API_URL, FALLBACK]:
        try:
            method = kwargs.pop("method", "post")
            r = getattr(requests, method)(f"{base}{endpoint}", timeout=120, **kwargs)
            r.raise_for_status(); return r.json()
        except Exception as e: last = e
    raise last

def badge(sev):
    cls = f"badge-{sev.lower()}" if sev.lower() in ("mild","moderate","severe","detected") else "badge-detected"
    return f'<span class="badge {cls}">{sev.upper()}</span>'

def card(v, l):
    return f'<div class="card"><div class="card-value">{v}</div><div class="card-label">{l}</div></div>'

# ── page ──────────────────────────────────────────────────────────────────
st.markdown("## 🔬 New Analysis")
st.markdown("Upload a dental X-ray to detect pathologies, measure bone loss, and generate AI explanations.")
st.divider()

left, right = st.columns([1, 1.6], gap="large")

with left:
    uploaded = st.file_uploader("Drop an X-ray here", type=["jpg","jpeg","png","dcm"], label_visibility="collapsed")
    if uploaded:
        st.image(uploaded, caption=f"📁 {uploaded.name}", use_column_width=True)

    xray_type = st.selectbox("X-Ray Type", ["panoramic","periapical","bitewing"],
        format_func=lambda x: {"panoramic":"🦷 Panoramic","periapical":"🔍 Periapical","bitewing":"📐 Bitewing"}[x])
    conf     = st.slider("Confidence Threshold", 0.10, 0.90, 0.30, 0.05)
    explain  = st.checkbox("Generate AI Explanation Overlay", value=True)
    pid = st.text_input("Patient Name / ID", placeholder="e.g. Omar mahmoud 676")

    confirmed = True
    if pid.strip():
        if patient_exists(pid):
            st.warning(f"⚠️ **'{pid.strip()}'** already exists in the database.")
            st.caption("This X-ray will be added to their existing record.")
            confirmed = st.checkbox("✅ Yes, add to this patient's record", value=False, key="confirm_existing")
            if not confirmed:
                st.info("Tick the box above to continue, or enter a different patient name.")
        else:
            st.success(f"✅ New patient — **'{pid.strip()}'** will be created.")

    run = st.button("🔍  Run Analysis", type="primary", use_container_width=True,
                    disabled=not uploaded or (pid.strip() != "" and not confirmed))

with right:
    if not uploaded:
        st.markdown("""
        <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;
                    height:420px;background:#1e2333;border-radius:16px;border:2px dashed #2a2f3e;">
            <div style="font-size:4rem">🦷</div>
            <div style="color:#475569;margin-top:12px;font-size:.9rem">Upload an X-ray to begin</div>
        </div>""", unsafe_allow_html=True)

    if run and uploaded:
        with st.spinner("🧠 Running AI analysis…"):
            try:
                result = call_api("/analyze", method="post",
                    files={"file":(uploaded.name, uploaded.getvalue(), uploaded.type)},
                    params={"xray_type":xray_type,"conf_threshold":conf,
                            "generate_explanation":explain,**({"patient_id":pid} if pid else {})})
            except Exception as e:
                st.error(f"❌ {e}"); st.stop()

        if result.get("demo_mode"):
            st.markdown('<div class="demo-banner">⚠️ <strong>Demo Mode</strong> — no trained weights. '
                        'Sample detections shown.</div>', unsafe_allow_html=True)

        dets = result.get("detections", [])
        bone = result.get("bone_loss", {})

        c1,c2,c3,c4 = st.columns(4)
        c1.markdown(card(len(dets), "Findings"), unsafe_allow_html=True)
        c2.markdown(card(f"{bone.get('max_loss_mm',0):.1f} mm", "Max Bone Loss"), unsafe_allow_html=True)
        c3.markdown(card(bone.get("severity","—").title(), "BL Severity"), unsafe_allow_html=True)
        c4.markdown(card(f"{result.get('inference_ms',0):.0f} ms", "Speed"), unsafe_allow_html=True)

        t1, t2, t3 = st.tabs(["🔎 Detections", "🧠 Overlay", "📥 Export"])

        with t1:
            if not dets:
                st.info("No pathologies detected above threshold.")
            else:
                df = pd.DataFrame(dets)
                df["Tooth (FDI)"] = df["tooth_number"].fillna("—").astype(str)
                df["Pathology"]   = df["class_name"].str.replace("_"," ").str.title()
                df["Confidence"]  = (df["confidence"]*100).round(1).astype(str)+"%"
                df["Severity"]    = df["severity"].apply(badge)
                st.markdown(df[["Tooth (FDI)","Pathology","Confidence","Severity"]]
                            .to_html(escape=False, index=False), unsafe_allow_html=True)
                st.divider()
                cnt = df["Pathology"].value_counts().reset_index()
                cnt.columns = ["Pathology","Count"]
                fig = px.bar(cnt, x="Pathology", y="Count", color="Count",
                             color_continuous_scale="Blues", template="plotly_dark")
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                  margin=dict(t=10,b=0), coloraxis_showscale=False)
                st.plotly_chart(fig, use_container_width=True)

        with t2:
            ob64 = result.get("explanation_overlay")
            if ob64:
                st.image(Image.open(io.BytesIO(base64.b64decode(ob64))),
                         caption="AI Detection Overlay", use_column_width=True)
            summary = result.get("explanation_summary")
            if summary: st.info(summary)
            if not ob64 and not summary: st.info("No explanation generated.")

        with t3:
            st.download_button("📥 Download JSON Report",
                data=json.dumps(result, indent=2, default=str),
                file_name=f"dental_{result.get('analysis_id','')[:8]}.json",
                mime="application/json", use_container_width=True)
            st.caption(f"Analysis ID: `{result.get('analysis_id','—')}`")
