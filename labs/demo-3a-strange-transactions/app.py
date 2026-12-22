"""Demo 3A: find strange card transactions without fraud labels."""
from pathlib import Path
import numpy as np, pandas as pd, plotly.express as px, streamlit as st
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler
from sklearn.svm import OneClassSVM

HERE = Path(__file__).parent

@st.cache_data
def load():
    d = HERE / "data"
    return pd.read_csv(d / "card_stream.csv"), pd.read_csv(d / "investigator_findings.csv")

def features(df):
    return pd.DataFrame(dict(log_amount=np.log1p(df.amount_sgd), log_km=np.log1p(df.km_from_last_txn), log_gap=np.log(df.hours_since_last_txn + .01),
                             txns_1h=df.txns_in_last_hour, night=((df.hour < 6) | (df.hour > 22)).astype(int), online=df.online))

@st.cache_data(show_spinner="Scoring...")
def scores():
    df, _ = load(); X = RobustScaler().fit_transform(features(df))
    rows = X[np.random.default_rng(0).choice(len(X), 3000, replace=False)]
    return pd.DataFrame({
        "Largest z-score": np.abs((X - X.mean(0)) / X.std(0)).max(1),
        "Isolation forest": -IsolationForest(n_estimators=300, random_state=0).fit(X).score_samples(X),
        "Local outlier factor": -LocalOutlierFactor(n_neighbors=60, novelty=True).fit(rows).score_samples(X),
        "One-class SVM": -OneClassSVM(nu=0.02, gamma=0.1).fit(rows).decision_function(X)})

st.set_page_config(page_title="Demo 3A · Strange transactions", layout="wide")
st.title("Nobody labelled the fraud. Find the strange payments anyway")
df, found = load(); S = scores()
budget = st.sidebar.slider("Alerts your team can investigate", 40, 600, 150, 10)
det = st.sidebar.selectbox("Detector", list(S.columns), 1)
top = S[det].nlargest(budget).index
tabs = st.tabs(["1 · Raw data", "2 · Review queue", "3 · Compare detectors", "Prompts"])
with tabs[0]:
    st.dataframe(df.head(100), width="stretch")
    a, b = st.columns(2)
    a.plotly_chart(px.histogram(df, x="amount_sgd", log_y=True, title="Amounts"), width="stretch")
    b.plotly_chart(px.histogram(df, x="hour", nbins=24, title="Hour of day"), width="stretch")
with tabs[1]:
    q = df.loc[top].assign(score=S.loc[top, det].round(3))
    med = df[["amount_sgd", "km_from_last_txn", "txns_in_last_hour"]].median()
    q["why_look"] = [", ".join(w for w, c in [("large amount", r.amount_sgd > 8 * med.amount_sgd), ("far from last payment", r.km_from_last_txn > 100), ("burst of payments", r.txns_in_last_hour >= 4), ("night", r.hour < 6)] if c) or "unusual combination" for r in q.itertuples()]
    st.dataframe(q, width="stretch")
    view = df.assign(flag=np.where(df.index.isin(top), "flagged", "normal"))
    st.plotly_chart(px.scatter(view, x="amount_sgd", y="km_from_last_txn", color="flag", log_x=True, log_y=True, opacity=.5), width="stretch")
    st.warning("An anomaly score says 'look here', never 'this is fraud'. A person decides.")
    st.download_button("Download review_queue.csv", q.to_csv(index=False), "review_queue.csv")
with tabs[2]:
    if st.checkbox("Reveal what investigators confirmed"):
        y = found.confirmed_fraud.to_numpy(); out = []
        for n in S.columns:
            t = S[n].nlargest(budget).index
            row = dict(detector=n, alerts=budget, frauds_found=int(y[t].sum()), precision=y[t].mean(), recall=y[t].sum() / y.sum())
            for p in ["big_spend", "far_away", "card_testing", "night_burst"]:
                mask = found.pattern == p; row[p] = found.index[mask].isin(t).mean()
            out.append(row)
        res = pd.DataFrame(out).set_index("detector")
        st.dataframe(res.style.format("{:.0%}", subset=res.columns[2:]), width="stretch")
        st.plotly_chart(px.bar(res[["precision", "recall"]], barmode="group"), width="stretch")
        st.info("No single detector wins every pattern. Which would you run together?")
with tabs[3]:
    st.markdown((HERE / "PROMPTS.md").read_text())
