"""Demo 1A: card fraud detection. Compare algorithms and balancing methods.  Run: streamlit run app.py"""
from pathlib import Path
import numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

HERE = Path(__file__).parent
MODELS = ["Logistic regression", "Decision tree", "Support vector machine", "Random forest", "XGBoost"]
BALANCE = ["None", "Class weights", "Random oversampling", "Random undersampling", "SMOTE"]

@st.cache_data
def load():
    return pd.read_csv(HERE / "data" / "card_transactions.csv")

def prep(df):
    cat = ["merchant_category", "channel"]
    num = [c for c in df.columns if c not in cat + ["txn_id", "is_fraud"]]
    return ColumnTransformer([("num", Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])

def make_model(name, weighted, pos_weight):
    w = "balanced" if weighted else None
    if name == "Logistic regression": return LogisticRegression(max_iter=2000, class_weight=w)
    if name == "Decision tree": return DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, class_weight=w, random_state=0)
    if name == "Support vector machine": return SVC(C=1.0, class_weight=w, random_state=0)
    if name == "Random forest": return RandomForestClassifier(n_estimators=150, min_samples_leaf=5, class_weight=w, random_state=0, n_jobs=-1)
    return XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.08, scale_pos_weight=pos_weight if weighted else 1.0, eval_metric="logloss", random_state=0)

def resample(method, X, y):
    sampler = {"Random oversampling": RandomOverSampler, "Random undersampling": RandomUnderSampler, "SMOTE": SMOTE}.get(method)
    return (X, y) if sampler is None else sampler(random_state=0).fit_resample(X, y)

def score(model, X):
    if hasattr(model, "predict_proba"): return model.predict_proba(X)[:, 1]
    return 1 / (1 + np.exp(-model.decision_function(X)))      # SVM margin squashed to 0-1: a ranking score, not a probability

@st.cache_resource(show_spinner="Training...")
def run(model_name, method, leak=False):
    df = load(); X, y = df.drop(columns=["txn_id", "is_fraud"]), df.is_fraud.to_numpy()
    p = prep(df); Z = p.fit(X).transform(X) if leak else None
    if leak:   # the WRONG order, kept here on purpose: balance first, split second
        Z, y2 = resample(method, Z, y)
        Xtr, Xtmp, ytr, ytmp = train_test_split(Z, y2, test_size=0.4, stratify=y2, random_state=42)
        Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.5, stratify=ytmp, random_state=42)
    else:
        Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=42)
        Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.5, stratify=ytmp, random_state=42)
        Xtr, Xva, Xte = p.fit_transform(Xtr), p.transform(Xva), p.transform(Xte)
        Xtr, ytr = resample(method, Xtr, ytr)
    if model_name == "Support vector machine" and len(ytr) > 6000:      # RBF-SVM slows sharply with rows
        keep, _, ytr, _ = train_test_split(Xtr, ytr, train_size=6000, stratify=ytr, random_state=0); Xtr = keep
    model = make_model(model_name, method == "Class weights", (ytr == 0).sum() / max((ytr == 1).sum(), 1)).fit(Xtr, ytr)
    return dict(n_train=len(ytr), fraud_train=int(ytr.sum()), yva=yva, pva=score(model, Xva), yte=yte, pte=score(model, Xte))

def metrics(y, p, t):
    yh = (p >= t).astype(int)
    return dict(accuracy=accuracy_score(y, yh), precision=precision_score(y, yh, zero_division=0), recall=recall_score(y, yh),
                F1=f1_score(y, yh), ROC_AUC=roc_auc_score(y, p), PR_AUC=average_precision_score(y, p))

def best_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p); f = 2 * pr * rc / np.clip(pr + rc, 1e-9, None)
    return float(th[np.argmax(f[:-1])])

st.set_page_config(page_title="Demo 1A · Card fraud", layout="wide")
st.title("Catch the fraud hiding in 30,000 card payments")
df = load()
tab_data, tab_one, tab_cmp, tab_prompt = st.tabs(["1 · Raw data", "2 · One model", "3 · Compare", "Prompts"])

with tab_data:
    a, b, c = st.columns(3)
    a.metric("Transactions", f"{len(df):,}"); b.metric("Fraud cases", int(df.is_fraud.sum())); c.metric("Fraud rate", f"{df.is_fraud.mean():.2%}")
    st.info(f"A model that says 'never fraud' is {1 - df.is_fraud.mean():.1%} accurate and catches nothing. Accuracy is the wrong scoreboard here.")
    st.dataframe(df.head(200), width="stretch")
    st.plotly_chart(px.histogram(df, x="hour", color="is_fraud", barmode="overlay", histnorm="percent"), width="stretch")

with tab_one:
    c1, c2, c3 = st.columns(3)
    name = c1.selectbox("Algorithm", MODELS); method = c2.selectbox("Balancing (training data only)", BALANCE)
    r = run(name, method)
    tuned = best_threshold(r["yva"], r["pva"])
    t = c3.slider("Decision threshold", 0.01, 0.99, float(np.clip(round(tuned, 2), 0.01, 0.99)), 0.01, help="Starts at the best-F1 threshold found on the VALIDATION split")
    m = metrics(r["yte"], r["pte"], t)
    st.caption(f"Trained on {r['n_train']:,} rows ({r['fraud_train']:,} fraud). Scores below are on the untouched TEST split.")
    for col, (k, v) in zip(st.columns(6), m.items()): col.metric(k, f"{v:.3f}")
    cm = confusion_matrix(r["yte"], (r["pte"] >= t).astype(int))
    left, mid, right = st.columns(3)
    left.plotly_chart(px.imshow(cm, text_auto=True, x=["pred genuine", "pred fraud"], y=["genuine", "fraud"], title="Confusion matrix", color_continuous_scale="Oranges"), width="stretch")
    fpr, tpr, _ = roc_curve(r["yte"], r["pte"])
    mid.plotly_chart(px.line(x=fpr, y=tpr, labels=dict(x="false positive rate", y="recall"), title="ROC curve"), width="stretch")
    pr, rc, _ = precision_recall_curve(r["yte"], r["pte"])
    right.plotly_chart(px.line(x=rc, y=pr, labels=dict(x="recall", y="precision"), title="Precision-recall curve"), width="stretch")
    miss, check = st.slider("Cost of one missed fraud (S$)", 100, 5000, 1200, 100), st.slider("Cost of checking one alert (S$)", 1, 100, 15)
    cost = cm[1, 0] * miss + (cm[0, 1] + cm[1, 1]) * check
    st.metric("Cost on the test split at this threshold", f"S$ {cost:,.0f}")

with tab_cmp:
    name = st.selectbox("Algorithm to test with every balancing method", MODELS, key="cmp")
    if st.button("Compare balancing methods"):
        out = []
        for method in BALANCE:
            r = run(name, method)
            out.append(dict(balancing=method, train_rows=r["n_train"], **metrics(r["yte"], r["pte"], 0.5)))
        res = pd.DataFrame(out).set_index("balancing")
        st.subheader("At the default threshold 0.50"); st.dataframe(res.style.format("{:.3f}", subset=res.columns[1:]), width="stretch")
        st.plotly_chart(px.bar(res[["precision", "recall", "F1", "PR_AUC"]], barmode="group"), width="stretch")
        st.info("Read recall and precision together: balancing usually buys recall with precision. PR-AUC shows whether the ranking itself improved.")
    if st.button("Compare algorithms (no balancing vs SMOTE)"):
        out = []
        for m_ in MODELS:
            for method in ["None", "SMOTE"]:
                r = run(m_, method); t = best_threshold(r["yva"], r["pva"])
                out.append(dict(algorithm=m_, balancing=method, threshold=t, **metrics(r["yte"], r["pte"], t)))
        res = pd.DataFrame(out)
        st.dataframe(res.style.format("{:.3f}", subset=res.columns[2:]), width="stretch")
        st.plotly_chart(px.bar(res, x="algorithm", y="F1", color="balancing", barmode="group"), width="stretch")
    st.subheader("The leakage trap")
    if st.checkbox("Balance BEFORE splitting (the wrong way) and compare"):
        a, b = run("Random forest", "Random oversampling"), run("Random forest", "Random oversampling", leak=True)
        st.dataframe(pd.DataFrame({"split first (honest)": metrics(a["yte"], a["pte"], .5), "balance first (leaked)": metrics(b["yte"], b["pte"], .5)}).T.style.format("{:.3f}"))
        st.warning("Copies of the same fraud rows sit in both train and test, so the leaked score looks brilliant and would collapse in production.")

with tab_prompt:
    st.markdown((HERE / "PROMPTS.md").read_text())
