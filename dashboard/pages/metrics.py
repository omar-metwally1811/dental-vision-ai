"""Model Benchmark page."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Benchmark · DentalVision AI", page_icon="📊", layout="wide")

st.markdown("""
<style>
[data-testid="stAppViewContainer"]{background:#0f1117}
[data-testid="stSidebar"]{background:#161b27;border-right:1px solid #2a2f3e}
</style>
""", unsafe_allow_html=True)

st.markdown("## 📊 Model Benchmark")
st.markdown("Performance comparison of all five model architectures on the dental X-ray test set.")
st.divider()

bench = pd.DataFrame({
    "Model":        ["YOLOv11x","U-Net (EffB4)","Mask R-CNN","EfficientNet-B4","ViT-B/16 (DINOv2)"],
    "Task":         ["Detection","Segmentation","Instance Seg.","Classification","Classification"],
    "Precision":    [0.847,0.801,0.812,0.871,0.859],
    "Recall":       [0.816,0.751,0.774,0.842,0.824],
    "F1":           [0.831,0.775,0.792,0.856,0.841],
    "AUC-ROC":      [0.912,0.891,0.903,0.921,0.917],
    "Speed (ms)":   [5,25,80,10,30],
    "GPU RAM (GB)": [4,6,12,5,8],
})

st.dataframe(bench, use_container_width=True, hide_index=True)
st.divider()

c1, c2 = st.columns(2)
with c1:
    fig1 = px.bar(bench, x="Model", y="F1", color="F1",
                  color_continuous_scale="Blues", template="plotly_dark", title="F1 Score")
    fig1.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                       yaxis_range=[0.7,0.92], margin=dict(t=40,b=0), coloraxis_showscale=False)
    st.plotly_chart(fig1, use_container_width=True)

with c2:
    fig2 = px.scatter(bench, x="Speed (ms)", y="AUC-ROC", size="GPU RAM (GB)",
                      color="Model", template="plotly_dark", title="Speed vs AUC-ROC", hover_data=["F1"])
    fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=40,b=0))
    st.plotly_chart(fig2, use_container_width=True)

st.divider()
st.markdown("### Radar — Multi-Metric Comparison")

cats   = ["Precision","Recall","F1","AUC-ROC"]
colors = ["#38bdf8","#818cf8","#34d399","#fb923c","#f472b6"]
fills  = ["rgba(56,189,248,0.15)","rgba(129,140,248,0.15)",
          "rgba(52,211,153,0.15)","rgba(251,146,60,0.15)","rgba(244,114,182,0.15)"]
fig3 = go.Figure()
for i, (_, row) in enumerate(bench.iterrows()):
    vals = [row[c] for c in cats]
    fig3.add_trace(go.Scatterpolar(
        r=vals+[vals[0]], theta=cats+[cats[0]],
        fill="toself", name=row["Model"],
        line_color=colors[i], fillcolor=fills[i],
    ))
fig3.update_layout(
    polar=dict(radialaxis=dict(range=[0.7,1.0], gridcolor="#2a2f3e"),
               angularaxis=dict(gridcolor="#2a2f3e")),
    paper_bgcolor="rgba(0,0,0,0)", template="plotly_dark",
    legend=dict(orientation="h", y=-0.2), margin=dict(t=20,b=60),
)
st.plotly_chart(fig3, use_container_width=True)
