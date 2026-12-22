"""Demo 2A: customer segmentation with K-Means, the elbow method, hierarchical clustering and nearest neighbours."""
from pathlib import Path
import matplotlib.pyplot as plt, numpy as np, pandas as pd, plotly.express as px, streamlit as st
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent

@st.cache_data
def load():
    return pd.read_csv(HERE / "data" / "members.csv")

@st.cache_data
def matrix(cols, scale):
    X = SimpleImputer(strategy="median").fit_transform(load()[list(cols)])
    return StandardScaler().fit_transform(X) if scale else X

@st.cache_data(show_spinner="Trying k = 2 to 10...")
def sweep(cols, scale):
    X = matrix(cols, scale); out = []
    for k in range(2, 11):
        km = KMeans(k, n_init=10, random_state=0).fit(X)
        out.append(dict(k=k, inertia=km.inertia_, silhouette=silhouette_score(X, km.labels_, sample_size=1500, random_state=0)))
    return pd.DataFrame(out)

st.set_page_config(page_title="Demo 2A · Customer segments", layout="wide")
st.title("3,000 members, no labels: who are they?")
df = load(); allcols = [c for c in df.columns if c != "customer_id"]
cols = tuple(st.sidebar.multiselect("Features used", allcols, allcols)) or tuple(allcols)
scale = st.sidebar.checkbox("Scale features first", True)
tabs = st.tabs(["1 · Raw data", "2 · Elbow", "3 · K-Means segments", "4 · Hierarchical", "5 · Lookalikes", "Prompts"])
X = matrix(cols, scale)
with tabs[0]:
    st.dataframe(df.head(100), width="stretch"); st.dataframe(df.describe().T, width="stretch")
with tabs[1]:
    s = sweep(cols, scale); a, b = st.columns(2)
    a.plotly_chart(px.line(s, x="k", y="inertia", markers=True, title="Elbow: where does the fall flatten?"), width="stretch")
    b.plotly_chart(px.line(s, x="k", y="silhouette", markers=True, title="Silhouette: higher = better separated"), width="stretch")
    st.info("Untick 'Scale features first' and watch income (in dollars) swallow every other feature.")
with tabs[2]:
    k = st.slider("k", 2, 10, 5)
    km = KMeans(k, n_init=10, random_state=0).fit(X); pts = PCA(2).fit_transform(X)
    st.plotly_chart(px.scatter(x=pts[:, 0], y=pts[:, 1], color=km.labels_.astype(str), labels=dict(x="PC1", y="PC2", color="segment"), opacity=.55), width="stretch")
    prof = df.assign(segment=km.labels_).groupby("segment")[list(cols)].median(); prof.insert(0, "members", pd.Series(km.labels_).value_counts().sort_index())
    st.subheader("Segment profiles (medians)"); st.dataframe(prof.style.background_gradient(cmap="Oranges"), width="stretch")
    st.write("Now name each segment and write ONE action for it. A segment nobody can act on is not useful.")
    st.download_button("Download segments.csv", df.assign(segment=km.labels_).to_csv(index=False), "segments.csv")
with tabs[3]:
    n = st.slider("Members drawn in the tree", 50, 400, 150, 50); method = st.selectbox("Linkage", ["ward", "average", "complete", "single"])
    idx = np.random.default_rng(0).choice(len(X), n, replace=False)
    fig, ax = plt.subplots(figsize=(12, 4)); dendrogram(linkage(X[idx], method=method), no_labels=True, ax=ax); ax.set_ylabel("merge distance"); st.pyplot(fig)
    k2 = st.slider("Cut the tree into", 2, 10, 5)
    hl = AgglomerativeClustering(k2, linkage=method).fit_predict(X); kl = KMeans(k2, n_init=10, random_state=0).fit_predict(X)
    st.dataframe(pd.DataFrame({"silhouette": [silhouette_score(X, kl), silhouette_score(X, hl)]}, index=["K-Means", f"Hierarchical ({method})"]).style.format("{:.3f}"))
    st.metric("Agreement between the two methods (adjusted Rand index, 1 = identical)", f"{adjusted_rand_score(kl, hl):.3f}")
with tabs[4]:
    who = st.selectbox("Start from your best customer", df.sort_values("annual_spend_sgd", ascending=False).customer_id.head(50))
    n = st.slider("Neighbours", 3, 30, 10)
    nn = NearestNeighbors(n_neighbors=n + 1).fit(X); d, i = nn.kneighbors(X[[df.index[df.customer_id == who][0]]])
    st.dataframe(df.iloc[i[0]].assign(distance=d[0].round(2)), width="stretch")
    st.caption("Nearest-neighbour search is unsupervised: no labels, only distance. It powers 'customers like this one'.")
with tabs[5]:
    st.markdown((HERE / "PROMPTS.md").read_text())
