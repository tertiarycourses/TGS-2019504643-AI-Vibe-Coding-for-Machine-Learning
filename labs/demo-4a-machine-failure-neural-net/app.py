"""Demo 4A: a dense neural network predicts CNC machine failure."""
from pathlib import Path
import numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss, precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
FEATURES = ["air_temp_k", "process_temp_k", "spindle_rpm", "torque_nm", "tool_wear_min", "vibration_mm_s"]

@st.cache_data
def load():
    return pd.read_csv(HERE / "data" / "cnc_runs.csv")

@st.cache_data
def splits():
    df = load(); X, y = df[FEATURES], df.failure.to_numpy()
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=.4, stratify=y, random_state=42)
    Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=.5, stratify=ytmp, random_state=42)
    imp = SimpleImputer(strategy="median").fit(Xtr); sc = StandardScaler().fit(imp.transform(Xtr))
    f = lambda A: sc.transform(imp.transform(A))
    return f(Xtr), f(Xva), f(Xte), ytr, yva, yte

@st.cache_resource(show_spinner="Training the network epoch by epoch...")
def train(layers, activation, alpha, lr, epochs):
    Xtr, Xva, Xte, ytr, yva, yte = splits()
    net = MLPClassifier(hidden_layer_sizes=layers, activation=activation, alpha=alpha, learning_rate_init=lr, batch_size=128, random_state=0)
    hist, best, best_loss = [], None, 9e9
    import copy
    for e in range(1, epochs + 1):
        net.partial_fit(Xtr, ytr, classes=[0, 1])
        tr, va = log_loss(ytr, net.predict_proba(Xtr)), log_loss(yva, net.predict_proba(Xva))
        hist.append(dict(epoch=e, train_loss=tr, validation_loss=va))
        if va < best_loss: best, best_loss, best_epoch = copy.deepcopy(net), va, e
    return best, pd.DataFrame(hist), best_epoch

def metrics(y, p, t):
    yh = p >= t
    return dict(accuracy=accuracy_score(y, yh), precision=precision_score(y, yh, zero_division=0), recall=recall_score(y, yh), F1=f1_score(y, yh), ROC_AUC=roc_auc_score(y, p))

def best_t(y, p):
    pr, rc, th = precision_recall_curve(y, p); f = 2 * pr * rc / np.clip(pr + rc, 1e-9, None); return float(th[np.argmax(f[:-1])])

st.set_page_config(page_title="Demo 4A · Neural network", layout="wide")
st.title("Predict the spindle failure before it scraps the part")
df = load()
st.sidebar.header("Network")
n1 = st.sidebar.slider("Neurons in layer 1", 2, 128, 32); n2 = st.sidebar.slider("Neurons in layer 2 (0 = none)", 0, 64, 16)
act = st.sidebar.selectbox("Activation", ["relu", "tanh", "logistic"]); alpha = st.sidebar.select_slider("L2 penalty (alpha)", [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0], 1e-4)
lr = st.sidebar.select_slider("Learning rate", [1e-4, 1e-3, 1e-2, 1e-1], 1e-2); epochs = st.sidebar.slider("Epochs", 10, 150, 60, 10)
layers = (n1,) if n2 == 0 else (n1, n2)
tabs = st.tabs(["1 · Raw data", "2 · Train", "3 · Evaluate", "4 · Compare", "Prompts"])
Xtr, Xva, Xte, ytr, yva, yte = splits()
net, hist, be = train(layers, act, alpha, lr, epochs)
pva, pte = net.predict_proba(Xva)[:, 1], net.predict_proba(Xte)[:, 1]
with tabs[0]:
    st.metric("Failure rate", f"{df.failure.mean():.1%}"); st.dataframe(df.head(100), width="stretch")
    st.plotly_chart(px.scatter(df.sample(4000, random_state=0), x="spindle_rpm", y="torque_nm", color="failure", opacity=.6, title="Failures hide at both power extremes: no straight line separates them"), width="stretch")
with tabs[1]:
    w = sum(c.size for c in net.coefs_) + sum(b.size for b in net.intercepts_)
    a, b, c = st.columns(3); a.metric("Shape", " → ".join(map(str, (len(FEATURES),) + layers + (1,)))); b.metric("Weights learned", w); c.metric("Best epoch (lowest validation loss)", be)
    st.plotly_chart(px.line(hist, x="epoch", y=["train_loss", "validation_loss"], title="Cross-entropy loss per epoch").add_vline(x=be, line_dash="dash"), width="stretch")
    st.caption("Try: 2 neurons (underfits) · 128+64 with alpha 1e-5 for 150 epochs (overfits) · learning rate 0.1 (jumpy).")
with tabs[2]:
    t = st.slider("Threshold", .01, .99, float(np.clip(round(best_t(yva, pva), 2), .01, .99)), .01)
    for col, (k, v) in zip(st.columns(5), metrics(yte, pte, t).items()): col.metric(k, f"{v:.3f}")
    l, r = st.columns(2)
    l.plotly_chart(px.imshow(confusion_matrix(yte, pte >= t), text_auto=True, x=["pred OK", "pred fail"], y=["OK", "fail"], color_continuous_scale="Oranges"), width="stretch")
    fpr, tpr, _ = roc_curve(yte, pte); r.plotly_chart(px.line(x=fpr, y=tpr, labels=dict(x="false positive rate", y="recall"), title="ROC curve"), width="stretch")
with tabs[3]:
    if st.button("Compare with logistic regression and random forest"):
        out = {}
        for n, m in {"Logistic regression": LogisticRegression(max_iter=2000), "Random forest": RandomForestClassifier(200, min_samples_leaf=3, random_state=0, n_jobs=-1), "Neural network": net}.items():
            if n != "Neural network": m.fit(Xtr, ytr)
            out[n] = metrics(yte, m.predict_proba(Xte)[:, 1], best_t(yva, m.predict_proba(Xva)[:, 1]))
        res = pd.DataFrame(out).T; st.dataframe(res.style.format("{:.3f}"), width="stretch")
        st.plotly_chart(px.bar(res[["precision", "recall", "F1"]], barmode="group"), width="stretch")
        st.info("The network beats the straight line. On tabular data a tree ensemble often matches or beats it: always compare.")
with tabs[4]:
    st.markdown((HERE / "PROMPTS.md").read_text())
