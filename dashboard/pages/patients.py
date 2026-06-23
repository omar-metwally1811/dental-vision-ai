"""Patients & Database Viewer — organized with search."""
import os
import pandas as pd
import plotly.express as px
import streamlit as st
from sqlalchemy import create_engine, text

st.set_page_config(page_title="Database · DentalVision AI", page_icon="🗄️", layout="wide")

st.markdown("""
<style>
[data-testid="stAppViewContainer"]{background:#0f1117}
[data-testid="stSidebar"]{background:#161b27;border-right:1px solid #2a2f3e}
.stat-box{background:#1e2333;border:1px solid #2a2f3e;border-radius:12px;
           padding:18px;text-align:center;margin-bottom:4px}
.stat-num{font-size:2rem;font-weight:800;color:#38bdf8}
.stat-lbl{font-size:.72rem;color:#64748b;text-transform:uppercase;letter-spacing:.08em;margin-top:4px}
.section{font-size:1.05rem;font-weight:700;color:#e2e8f0;
          border-left:3px solid #38bdf8;padding-left:10px;margin:24px 0 12px}
.badge{display:inline-block;padding:2px 10px;border-radius:99px;font-size:.7rem;font-weight:700}
.badge-mild{background:#1a3a1e;color:#4ade80}
.badge-moderate{background:#3a2a10;color:#fb923c}
.badge-severe{background:#3a1212;color:#f87171}
.badge-detected{background:#1a2a3a;color:#60a5fa}
.badge-completed{background:#1a2a3a;color:#60a5fa}
.search-row{display:flex;gap:12px;align-items:center;margin-bottom:12px}
</style>
""", unsafe_allow_html=True)

DB_URL     = os.getenv("DATABASE_URL","postgresql://dental:dental123@db:5432/dentalvision")
FALLBACK   = "postgresql://dental:dental123@localhost:5432/dentalvision"

@st.cache_resource
def get_engine():
    for url in [DB_URL, FALLBACK]:
        try:
            eng = create_engine(url, pool_pre_ping=True)
            with eng.connect(): return eng
        except Exception: pass
    return None

def q(sql, engine):
    try:
        with engine.connect() as c:
            return pd.read_sql(text(sql), c)
    except Exception as e:
        st.error(f"Query error: {e}"); return pd.DataFrame()

def badge(sev):
    s = str(sev).lower()
    cls = f"badge-{s}" if s in ("mild","moderate","severe","detected","completed") else "badge-detected"
    return f'<span class="badge {cls}">{str(sev).upper()}</span>'

# ── connect ────────────────────────────────────────────────────────────────
engine = get_engine()
if not engine:
    st.error("❌ Cannot connect to database.")
    st.code("docker compose -f docker/docker-compose.yml up -d")
    st.stop()

# ── load data ──────────────────────────────────────────────────────────────
patients_df  = q("SELECT * FROM patients ORDER BY created_at DESC", engine)
analyses_df  = q("""
    SELECT
        COALESCE(p.patient_code, 'Unknown')        AS patient,
        s.study_type                               AS xray_type,
        a.status,
        a.inference_time_ms,
        COUNT(d.id)                                AS findings,
        TO_CHAR(a.created_at,'YYYY-MM-DD HH24:MI') AS date
    FROM ai_analyses a
    LEFT JOIN xray_studies s ON a.study_id   = s.id
    LEFT JOIN patients     p ON s.patient_id = p.id
    LEFT JOIN detections   d ON d.analysis_id = a.id
    GROUP BY p.patient_code, s.study_type, a.status, a.inference_time_ms, a.created_at
    ORDER BY a.created_at DESC
""", engine)
studies_df   = q("SELECT * FROM xray_studies ORDER BY created_at DESC", engine)
findings_df  = q("""
    SELECT
        COALESCE(p.patient_code,'Unknown') AS patient_id,
        a.status,
        s.study_type                       AS xray_type,
        d.pathology                        AS pathology,
        d.confidence                       AS confidence,
        d.severity                         AS severity,
        d.tooth_number                     AS tooth,
        TO_CHAR(a.created_at,'YYYY-MM-DD HH24:MI') AS date
    FROM detections d
    LEFT JOIN ai_analyses  a ON d.analysis_id = a.id
    LEFT JOIN xray_studies s ON a.study_id    = s.id
    LEFT JOIN patients     p ON s.patient_id  = p.id
    ORDER BY a.created_at DESC
""", engine)

# ── header ─────────────────────────────────────────────────────────────────
st.markdown("## 🗄️ Database Viewer")
st.divider()

# ── summary cards ──────────────────────────────────────────────────────────
c1,c2,c3,c4 = st.columns(4)
for col, num, lbl in [
    (c1, len(patients_df),  "Total Patients"),
    (c2, len(studies_df),   "X-Ray Studies"),
    (c3, len(analyses_df),  "AI Analyses"),
    (c4, len(findings_df),  "Findings Recorded"),
]:
    col.markdown(f'<div class="stat-box"><div class="stat-num">{num}</div>'
                 f'<div class="stat-lbl">{lbl}</div></div>', unsafe_allow_html=True)

st.divider()

# ══════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4 = st.tabs(["👤 Patients", "🔎 Findings", "🧠 Analyses", "📊 Charts"])

# ── TAB 1: Patients ────────────────────────────────────────────────────────
with tab1:
    col_p1, col_p2 = st.columns([3, 2])
    with col_p1:
        st.markdown("**🔍 Search Patient**")
        search_p = st.text_input("Search by name", placeholder="e.g. Omar, jasmin",
                                  key="search_pat", label_visibility="collapsed")
    with col_p2:
        st.markdown("**📅 Registered At**")
        search_date = st.text_input("Filter by date", placeholder="e.g. 2026-06-21",
                                     key="search_date", label_visibility="collapsed")

    df = patients_df.copy()
    if search_p:
        mask = df.apply(lambda r: search_p.lower() in str(r).lower(), axis=1)
        df = df[mask]
    if search_date:
        df = df[df["created_at"].astype(str).str.contains(search_date, case=False, na=False)]

    if df.empty:
        st.info("No patients found.")
    else:
        # rename for display
        rename = {"patient_code":"Patient ID / Name","age":"Age",
                  "gender":"Gender","created_at":"Registered At"}
        display = [c for c in rename if c in df.columns]
        st.dataframe(df[display].rename(columns=rename),
                     use_container_width=True, hide_index=True)
        st.caption(f"Showing {len(df)} of {len(patients_df)} patients")

# ── TAB 2: Findings ────────────────────────────────────────────────────────
with tab2:
    col_s1, col_s2, col_s3 = st.columns([2,1,1])
    with col_s1:
        st.markdown("**🔍 Search**")
        search_f = st.text_input("Search patient or pathology",
                                  placeholder="e.g. caries, Omar, severe",
                                  key="search_find", label_visibility="collapsed")
    with col_s2:
        st.markdown("**⚠️ Severity**")
        sev_filter = st.selectbox("Severity", ["All","mild","moderate","severe","detected"],
                                   key="sev_f", label_visibility="collapsed")
    with col_s3:
        st.markdown("**🦷 X-Ray Type**")
        type_filter = st.selectbox("X-Ray Type", ["All","panoramic","periapical","bitewing"],
                                    key="type_f", label_visibility="collapsed")

    df = findings_df.copy()
    if search_f:
        mask = df.apply(lambda r: search_f.lower() in str(r).lower(), axis=1)
        df = df[mask]
    if sev_filter != "All":
        df = df[df["severity"].str.lower() == sev_filter]
    if type_filter != "All":
        df = df[df["xray_type"] == type_filter]

    if df.empty:
        st.info("No findings match your filters.")
    else:
        show = df.copy()
        show["confidence"] = (show["confidence"] * 100).round(1).astype(str) + "%"
        show["tooth"]      = show["tooth"].apply(lambda x: "—" if pd.isna(x) else str(int(x)))
        show["pathology"]  = show["pathology"].str.replace("_"," ").str.title()
        show["Severity"]   = show["severity"].apply(badge)
        show = show.drop(columns=["severity"])
        show = show.rename(columns={
            "patient_id":"Patient","pathology":"Pathology",
            "confidence":"Confidence","xray_type":"X-Ray Type",
            "tooth":"Tooth (FDI)","date":"Date","status":"Status",
        })
        cols = ["Patient","Date","X-Ray Type","Pathology","Confidence","Tooth (FDI)","Severity"]
        cols = [c for c in cols if c in show.columns]
        st.markdown(show[cols].to_html(escape=False, index=False), unsafe_allow_html=True)
        st.caption(f"Showing {len(show)} findings")

# ── TAB 3: Analyses ────────────────────────────────────────────────────────
with tab3:
    ca1, ca2, ca3 = st.columns(3)
    with ca1:
        st.markdown("**👤 Patient**")
        f_patient = st.text_input("Patient", placeholder="e.g. Omar",
                                   key="a_patient", label_visibility="collapsed")
    with ca2:
        st.markdown("**🦷 X-Ray Type**")
        f_xray = st.selectbox("X-Ray Type", ["All","panoramic","periapical","bitewing"],
                               key="a_xray", label_visibility="collapsed")
    with ca3:
        st.markdown("**✅ Status**")
        f_status = st.selectbox("Status", ["All","completed","pending","failed"],
                                 key="a_status", label_visibility="collapsed")

    ca4, ca5, ca6 = st.columns(3)
    with ca4:
        st.markdown("**📅 Date**")
        f_date = st.text_input("Date", placeholder="e.g. 2026-06-21",
                                key="a_date", label_visibility="collapsed")
    with ca5:
        st.markdown("**🔎 Findings (min)**")
        f_findings_min = st.number_input("Min findings", min_value=0, value=0,
                                          key="a_find_min", label_visibility="collapsed")
    with ca6:
        st.markdown("**⚡ Max Time (ms)**")
        f_time_max = st.number_input("Max time ms", min_value=0, value=9999,
                                      key="a_time_max", label_visibility="collapsed")

    df = analyses_df.copy()
    if f_patient:
        df = df[df["patient"].str.contains(f_patient, case=False, na=False)]
    if f_xray != "All":
        df = df[df["xray_type"] == f_xray]
    if f_status != "All":
        df = df[df["status"] == f_status]
    if f_date:
        df = df[df["date"].str.contains(f_date, na=False)]
    df = df[df["findings"] >= f_findings_min]
    df = df[df["inference_time_ms"] <= f_time_max]

    if df.empty:
        st.info("No analyses match your filters.")
    else:
        rename = {"patient":"Patient","xray_type":"X-Ray Type","status":"Status",
                  "inference_time_ms":"Time (ms)","findings":"Findings","date":"Date"}
        st.dataframe(df.rename(columns=rename), use_container_width=True, hide_index=True)
        st.caption(f"Showing {len(df)} of {len(analyses_df)} analyses")

# ── TAB 4: Charts ─────────────────────────────────────────────────────────
with tab4:
    if findings_df.empty:
        st.info("No findings yet — run analyses to see charts.")
    else:
        c1, c2 = st.columns(2)

        with c1:
            cnt = findings_df["pathology"].str.replace("_"," ").str.title()\
                      .value_counts().reset_index()
            cnt.columns = ["Pathology","Count"]
            fig1 = px.bar(cnt, x="Count", y="Pathology", orientation="h",
                          color="Count", color_continuous_scale="Blues",
                          template="plotly_dark", title="Findings by Pathology")
            fig1.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                               plot_bgcolor="rgba(0,0,0,0)",
                               margin=dict(t=40,b=0), coloraxis_showscale=False)
            st.plotly_chart(fig1, use_container_width=True)

        with c2:
            sev = findings_df["severity"].value_counts().reset_index()
            sev.columns = ["Severity","Count"]
            fig2 = px.pie(sev, names="Severity", values="Count", hole=0.45,
                          color_discrete_map={"mild":"#4ade80","moderate":"#fb923c",
                                              "severe":"#f87171","detected":"#60a5fa"},
                          template="plotly_dark", title="Severity Breakdown")
            fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", margin=dict(t=40,b=0))
            st.plotly_chart(fig2, use_container_width=True)

        # findings per patient
        if "patient_id" in findings_df.columns:
            per_pat = findings_df.groupby("patient_id").size().reset_index(name="Findings")
            per_pat.columns = ["Patient","Findings"]
            fig3 = px.bar(per_pat, x="Patient", y="Findings", color="Findings",
                          color_continuous_scale="Purples", template="plotly_dark",
                          title="Findings per Patient")
            fig3.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                               plot_bgcolor="rgba(0,0,0,0)",
                               margin=dict(t=40,b=0), coloraxis_showscale=False)
            st.plotly_chart(fig3, use_container_width=True)

st.divider()
if st.button("🔄 Refresh Data", use_container_width=True):
    st.cache_resource.clear()
    st.rerun()
