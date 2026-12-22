"""Demo 2B: PCA compresses 24 wind-turbine sensors and exposes a failing bearing."""
from pathlib import Path
import numpy as np, pandas as pd, plotly.express as px, streamlit as st
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent

@st.cache_data
def load():
    return pd.read_csv(HERE / "data" / "turbine_sensors.csv", parse_dates=["reading_time"])

st.set_page_config(page_title="Demo 2B · Turbine PCA", layout="wide")
st.title("24 sensors, 3 numbers: watch a bearing begin to fail")
df = load(); S = df.drop(columns="reading_time")
healthy = st.sidebar.slider("Hours used as the healthy baseline", 500, 1900, 1500, 100)
scale = st.sidebar.checkbox("Standardise sensors first", True)
sc = StandardScaler(with_std=scale).fit(S.iloc[:healthy]); Z = sc.transform(S)
full = PCA().fit(Z[:healthy]); ev = full.explained_variance_ratio_
k = st.sidebar.slider("Components kept (k)", 1, 10, 3)
P = full.components_[:k]; scores = (Z - full.mean_) @ P.T; recon = scores @ P + full.mean_
err = ((Z - recon) ** 2).mean(axis=1)
tabs = st.tabs(["1 · Raw data", "2 · Variance", "3 · Eigenvectors", "4 · Compressed view", "5 · Early warning", "Prompts"])
with tabs[0]:
    st.dataframe(df.head(100), width="stretch")
    st.plotly_chart(px.imshow(S.corr(), color_continuous_scale="RdBu_r", zmin=-1, zmax=1, height=650, title="Many sensors move together: that redundancy is what PCA removes"), width="stretch")
with tabs[1]:
    a, b, c = st.columns(3); a.metric("Variance kept", f"{ev[:k].sum():.1%}"); b.metric("Numbers per reading", f"{k} instead of {S.shape[1]}"); c.metric("Compression", f"{S.shape[1] / k:.0f}×")
    t = pd.DataFrame({"component": np.arange(1, len(ev) + 1), "eigenvalue": full.explained_variance_, "cumulative": ev.cumsum()})
    l, r = st.columns(2)
    l.plotly_chart(px.bar(t.head(10), x="component", y="eigenvalue", title="Scree plot: eigenvalue = variance along that eigenvector"), width="stretch")
    r.plotly_chart(px.line(t.head(10), x="component", y="cumulative", markers=True, title="Cumulative variance").add_hline(y=.9, line_dash="dash"), width="stretch")
with tabs[2]:
    load_ = pd.DataFrame(P.T, index=S.columns, columns=[f"PC{i+1}" for i in range(k)])
    st.plotly_chart(px.imshow(load_, color_continuous_scale="RdBu_r", color_continuous_midpoint=0, height=700, text_auto=".2f", aspect="auto"), width="stretch")
    st.info("Read each column: which sensors have the big weights? Name the component (load? temperature? wear?). The name is your interpretation, not the algorithm's.")
with tabs[3]:
    view = pd.DataFrame({"PC1": scores[:, 0], "PC2": scores[:, 1] if k > 1 else 0, "PC3": scores[:, 2] if k > 2 else 0, "hour": np.arange(len(S))})
    st.plotly_chart(px.scatter_3d(view, x="PC1", y="PC2", z="PC3", color="hour", opacity=.6, height=650), width="stretch")
    st.download_button("Download compressed.csv", view.to_csv(index=False), "compressed.csv")
with tabs[4]:
    limit = np.quantile(err[:healthy], 0.995)
    out = pd.DataFrame({"reading_time": df.reading_time, "reconstruction_error": err})
    st.plotly_chart(px.line(out, x="reading_time", y="reconstruction_error").add_hline(y=limit, line_dash="dash", annotation_text="alarm limit (99.5% of healthy)"), width="stretch")
    after = np.arange(len(err)) >= healthy
    over = pd.Series((err > limit) & after).rolling(6).sum() >= 4
    st.metric("First sustained alarm", str(df.reading_time[over.idxmax()]) if over.any() else "none")
    worst = pd.Series(((Z - recon) ** 2)[-48:].mean(axis=0), index=S.columns).sort_values(ascending=False).head(6)
    st.bar_chart(worst); st.caption("Sensors the healthy model can no longer explain in the last 48 hours: send the technician here.")
with tabs[5]:
    st.markdown((HERE / "PROMPTS.md").read_text())
