"""Demo 1B: overfitting and regularisation on PCB defect inspection.  Run: streamlit run app.py"""
from pathlib import Path
import numpy as np, pandas as pd, plotly.express as px, streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).parent

@st.cache_data
def load():
    return pd.read_csv(HERE / "data" / "pcb_inspection.csv")

def splits():
    df = load(); X, y = df.drop(columns=["board_id", "defect"]), df.defect
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, train_size=0.4, stratify=y, random_state=7)
    Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.5, stratify=ytmp, random_state=7)
    return Xtr, Xva, Xte, ytr, yva, yte

def logistic(degree, penalty, C):
    kw = dict(C=C, max_iter=5000)
    if penalty == "none": kw["C"] = 1e6            # practically no penalty
    elif penalty == "L1": kw.update(l1_ratio=1.0, solver="liblinear")    # l1_ratio=1 is pure L1; 0 (default) is L2
    # standardise, build the interaction terms, standardise again so one penalty treats every weight fairly
    return make_pipeline(StandardScaler(), PolynomialFeatures(degree, include_bias=False), StandardScaler(), LogisticRegression(**kw))

@st.cache_data(show_spinner="Training...")
def evaluate(kind, degree=1, penalty="none", C=1.0, depth=3):
    Xtr, Xva, Xte, ytr, yva, yte = splits()
    m = (logistic(degree, penalty, C) if kind == "logistic" else DecisionTreeClassifier(max_depth=depth, random_state=0)).fit(Xtr, ytr)
    row = {}
    for n, X, y in (("train", Xtr, ytr), ("validation", Xva, yva), ("test", Xte, yte)):
        p = np.clip(m.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
        row[f"{n}_loss"] = log_loss(y, p); row[f"{n}_F1"] = f1_score(y, p >= .5); row[f"{n}_AUC"] = roc_auc_score(y, p)
    if kind == "logistic":
        w = m[-1].coef_[0]; row["weights"] = len(w); row["weights_zeroed"] = int((np.abs(w) < 1e-6).sum()); row["weight_size"] = float(np.abs(w).sum())
    return row

def show(row):
    a, b, c = st.columns(3)
    for col, n in zip((a, b, c), ("train", "validation", "test")):
        col.metric(f"{n} cross-entropy loss", f"{row[n + '_loss']:.3f}"); col.metric(f"{n} F1", f"{row[n + '_F1']:.3f}")
    gap = row["validation_loss"] - row["train_loss"]
    if gap > 0.15: st.error(f"Overfitting: validation loss is {gap:.2f} above training loss. The model memorised the training boards.")
    elif row["train_loss"] > 0.38: st.warning("Underfitting: even the training loss is high. The model is too simple for the pattern.")
    else: st.success("Train and validation agree and both are low: this model generalises.")

st.set_page_config(page_title="Demo 1B · Defect detection", layout="wide")
st.title("Stop your defect detector memorising the training boards")
tabs = st.tabs(["1 · Raw data", "2 · Under vs over", "3 · Regularise (L1 / L2)", "4 · Decision tree", "Prompts"])
df = load()
with tabs[0]:
    a, b, c = st.columns(3); a.metric("Boards inspected", len(df)); b.metric("Defect rate", f"{df.defect.mean():.0%}"); c.metric("Sensor columns", df.shape[1] - 2)
    st.dataframe(df.head(100), width="stretch")
    st.info("Six sensors describe the process. Twelve 'aux' sensors are noise. A flexible model happily finds patterns in them.")
with tabs[1]:
    st.write("Turn up the polynomial degree with no regularisation and watch the two losses separate.")
    d = st.select_slider("Model complexity (polynomial degree)", [1, 2, 3], 1)
    show(evaluate("logistic", degree=d))
    curve = pd.DataFrame([dict(degree=k, **evaluate("logistic", degree=k)) for k in (1, 2, 3)])
    st.plotly_chart(px.line(curve, x="degree", y=["train_loss", "validation_loss"], markers=True), width="stretch")
with tabs[2]:
    c1, c2, c3 = st.columns(3)
    pen = c1.radio("Penalty", ["none", "L2", "L1"], horizontal=True)
    deg = c2.select_slider("Polynomial degree", [1, 2, 3], 2)
    C = c3.select_slider("C (smaller = stronger penalty)", [0.001, 0.003, 0.01, 0.03, 0.1, 0.2, 0.3, 1, 3, 10], 0.2, disabled=pen == "none")
    row = evaluate("logistic", degree=deg, penalty=pen, C=C); show(row)
    a, b, c = st.columns(3); a.metric("Weights", row["weights"]); b.metric("Weights set to exactly 0", row["weights_zeroed"]); c.metric("Total weight size", f"{row['weight_size']:.1f}")
    if st.button("Compare none vs L2 vs L1"):
        res = pd.DataFrame([dict(penalty=p, **evaluate("logistic", degree=deg, penalty=p, C=C)) for p in ("none", "L2", "L1")]).set_index("penalty")
        st.dataframe(res[["train_loss", "validation_loss", "test_loss", "test_F1", "weights_zeroed", "weight_size"]].style.format("{:.3f}"), width="stretch")
        sweep = pd.DataFrame([dict(C=c_, penalty=p, loss=evaluate("logistic", degree=deg, penalty=p, C=c_)["validation_loss"]) for p in ("L1", "L2") for c_ in (0.003, 0.01, 0.03, 0.1, 0.2, 0.3, 1, 3, 10)])
        st.plotly_chart(px.line(sweep, x="C", y="loss", color="penalty", log_x=True, markers=True, title="Pick C on validation loss"), width="stretch")
with tabs[3]:
    depth = st.slider("Tree depth", 1, 20, 3)
    show(evaluate("tree", depth=depth))
    curve = pd.DataFrame([dict(depth=k, **evaluate("tree", depth=k)) for k in range(1, 16)])
    st.plotly_chart(px.line(curve, x="depth", y=["train_F1", "validation_F1"], markers=True, title="Deeper is not better"), width="stretch")
with tabs[4]:
    st.markdown((HERE / "PROMPTS.md").read_text())
