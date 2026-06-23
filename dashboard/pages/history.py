"""Patient History — full analysis details pulled directly from the database."""
import base64, io, json, os
import pandas as pd
import plotly.express as px
import streamlit as st
from sqlalchemy import create_engine, text
from PIL import Image

st.set_page_config(page_title="History · DentalVision AI", page_icon="📋", layout="wide")

st.markdown("""
<style>
[data-testid="stAppViewContainer"]{background:#0f1117}
[data-testid="stSidebar"]{background:#161b27;border-right:1px solid #2a2f3e}
.badge{display:inline-block;padding:3px 11px;border-radius:99px;font-size:.72rem;font-weight:700}
.badge-mild{background:#1a3a1e;color:#4ade80}
.badge-moderate{background:#3a2a10;color:#fb923c}
.badge-severe{background:#3a1212;color:#f87171}
.badge-detected{background:#1a2a3a;color:#60a5fa}
.info-row{display:flex;gap:32px;flex-wrap:wrap;margin-bottom:12px}
.info-item{background:#1e2333;border:1px solid #2a2f3e;border-radius:10px;
            padding:12px 20px;min-width:140px;text-align:center}
.info-val{font-size:1.3rem;font-weight:700;color:#38bdf8}
.info-lbl{font-size:.72rem;color:#64748b;text-transform:uppercase;letter-spacing:.06em;margin-top:3px}
</style>
""", unsafe_allow_html=True)

DB_URL   = os.getenv("DATABASE_URL","postgresql://dental:dental123@db:5432/dentalvision")
FALLBACK = "postgresql://dental:dental123@localhost:5432/dentalvision"

@st.cache_resource
def get_engine():
    for url in [DB_URL, FALLBACK]:
        try:
            eng = create_engine(url, pool_pre_ping=True)
            with eng.connect(): return eng
        except Exception: pass
    return None

def run_query(sql, engine, params=None):
    try:
        with engine.connect() as c:
            return pd.read_sql(text(sql), c, params=params)
    except Exception as e:
        st.error(f"Query error: {e}"); return pd.DataFrame()

def badge(sev):
    s = str(sev).lower()
    cls = f"badge-{s}" if s in ("mild","moderate","severe","detected") else "badge-detected"
    return f'<span class="badge {cls}">{str(sev).upper()}</span>'

engine = get_engine()
if not engine:
    st.error("❌ Cannot connect to the database.")
    st.stop()

# ── page ───────────────────────────────────────────────────────────────────
st.markdown("## 📋 Patient History")
st.caption("Search by patient ID or name to see all analyses, findings, overlays, and reports.")
st.divider()

col1, col2 = st.columns([4, 1])
with col1:
    search = st.text_input("Patient ID / Name", placeholder="e.g. Omar mahmoud 676, jasmin 123",
                            label_visibility="collapsed")
with col2:
    go = st.button("🔍 Search", type="primary", use_container_width=True)

if not search:
    st.stop()

if go or search:
    # find matching patients
    pat_df = run_query("""
        SELECT id, patient_code FROM patients
        WHERE LOWER(patient_code) LIKE LOWER(:term)
        ORDER BY created_at DESC
    """, engine, params={"term": f"%{search}%"})

    if pat_df.empty:
        st.warning(f"No patient found matching **{search}**.")
        st.stop()

    st.success(f"Found **{len(pat_df)}** patient(s) matching `{search}`")

    for _, pat in pat_df.iterrows():
        st.divider()
        st.markdown(f"### 👤 {pat['patient_code']}")

        # get all analyses for this patient
        analyses = run_query("""
            SELECT a.id, a.status, a.inference_time_ms, a.created_at,
                   a.processed_results, s.study_type
            FROM ai_analyses a
            JOIN xray_studies s ON a.study_id = s.id
            WHERE s.patient_id = :pid
            ORDER BY a.created_at DESC
        """, engine, params={"pid": pat["id"]})

        if analyses.empty:
            st.info("No analyses recorded for this patient.")
            continue

        st.markdown(f"**{len(analyses)} analysis record(s)**")

        for _, analysis in analyses.iterrows():
            date_str = str(analysis["created_at"])[:16]
            xray_type = analysis.get("study_type", "—")

            # get findings for this analysis
            findings = run_query("""
                SELECT pathology, confidence, severity, tooth_number
                FROM detections WHERE analysis_id = :aid
                ORDER BY confidence DESC
            """, engine, params={"aid": analysis["id"]})

            n_findings = len(findings)
            label = f"📅 {date_str}  ·  {xray_type.title()}  ·  {n_findings} finding(s)  ·  {analysis['status'].upper()}"

            with st.expander(label, expanded=(n_findings > 0)):

                # ── info cards ─────────────────────────────────────────────
                st.markdown(
                    f'<div class="info-row">'
                    f'<div class="info-item"><div class="info-val">{n_findings}</div><div class="info-lbl">Findings</div></div>'
                    f'<div class="info-item"><div class="info-val">{xray_type.title()}</div><div class="info-lbl">X-Ray Type</div></div>'
                    f'<div class="info-item"><div class="info-val">{int(analysis["inference_time_ms"] or 0)} ms</div><div class="info-lbl">AI Speed</div></div>'
                    f'<div class="info-item"><div class="info-val">{analysis["status"].title()}</div><div class="info-lbl">Status</div></div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                # ── findings table ─────────────────────────────────────────
                if not findings.empty:
                    st.markdown("**🔎 Findings**")
                    show = findings.copy()
                    show["pathology"]  = show["pathology"].str.replace("_"," ").str.title()
                    show["confidence"] = (show["confidence"] * 100).round(1).astype(str) + "%"
                    show["tooth_number"] = show["tooth_number"].apply(lambda x: "—" if pd.isna(x) else str(int(x)))
                    show["Severity"]   = show["severity"].apply(badge)
                    show = show.drop(columns=["severity"])
                    show = show.rename(columns={
                        "pathology":"Pathology","confidence":"Confidence",
                        "tooth_number":"Tooth (FDI)",
                    })
                    st.markdown(show[["Pathology","Confidence","Tooth (FDI)","Severity"]]
                                .to_html(escape=False, index=False), unsafe_allow_html=True)

                    # mini bar chart
                    cnt = findings["pathology"].str.replace("_"," ").str.title().value_counts().reset_index()
                    cnt.columns = ["Pathology","Count"]
                    fig = px.bar(cnt, x="Pathology", y="Count", color="Count",
                                 color_continuous_scale="Blues", template="plotly_dark", height=220)
                    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                      margin=dict(t=10,b=0,l=0,r=0), coloraxis_showscale=False,
                                      xaxis_title=None, yaxis_title=None)
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No findings saved for this analysis.")

                # ── overlay image from processed_results ───────────────────
                pr = analysis.get("processed_results")
                if pr:
                    if isinstance(pr, str):
                        try: pr = json.loads(pr)
                        except Exception: pr = {}
                    overlay_b64 = (pr.get("explanation_overlay") or
                                   pr.get("explanations", {}).get("overlay_b64"))
                    if overlay_b64:
                        st.markdown("**🧠 Detection Overlay**")
                        try:
                            img = Image.open(io.BytesIO(base64.b64decode(overlay_b64)))
                            st.image(img, use_column_width=True)
                        except Exception:
                            pass

                    # bone loss
                    bone = pr.get("bone_loss", pr.get("bone_loss_mm", {}))
                    if bone and bone.get("max_loss_mm", 0) > 0:
                        st.markdown(
                            f"**🦴 Bone Loss** — Max: `{bone['max_loss_mm']} mm` · "
                            f"Mean: `{bone.get('mean_loss_mm',0)} mm` · "
                            f"Severity: `{bone.get('severity','—').upper()}`"
                        )

                # ── download ────────────────────────────────────────────────
                st.download_button(
                    "📥 Download JSON Report",
                    data=json.dumps(dict(analysis), indent=2, default=str),
                    file_name=f"report_{str(analysis['id'])[:8]}.json",
                    mime="application/json",
                    key=f"dl_{analysis['id']}",
                )
