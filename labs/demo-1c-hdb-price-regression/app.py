"""Demo 1C: regression algorithms on resale-flat prices (synthetic).  Run: streamlit run app.py"""
from pathlib import Path
import numpy as np, pandas as pd, plotly.express as px, streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

HERE = Path(__file__).parent

@st.cache_data
def load():
    return pd.read_csv(HERE / "data" / "resale_flats.csv")

def models(alpha):
    return {"Linear regression": LinearRegression(), "Ridge (L2)": Ridge(alpha=alpha), "Lasso (L1)": Lasso(alpha=alpha * 100, max_iter=20000),
            "Decision tree": DecisionTreeRegressor(max_depth=12, random_state=0), "Random forest": RandomForestRegressor(n_estimators=150, random_state=0, n_jobs=-1),
            "XGBoost": XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.05, random_state=0)}

@st.cache_resource(show_spinner="Training...")
def fit(name, alpha=1.0):
    df = load(); X, y = df.drop(columns="resale_price_sgd"), df.resale_price_sgd
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42)
    cat = ["town", "flat_type"]; num = [c for c in X.columns if c not in cat]
    pre = ColumnTransformer([("num", Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
                             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])
    m = Pipeline([("prep", pre), ("model", models(alpha)[name])]).fit(Xtr, ytr)
    out = {}
    for part, Xp, yp in (("train", Xtr, ytr), ("test", Xte, yte)):
        p = m.predict(Xp); out[f"{part}_MAE"] = mean_absolute_error(yp, p); out[f"{part}_RMSE"] = mean_squared_error(yp, p) ** .5; out[f"{part}_R2"] = r2_score(yp, p)
    return m, out, yte.to_numpy(), m.predict(Xte)

st.set_page_config(page_title="Demo 1C · Resale prices", layout="wide")
st.title("Price a resale flat: which regression misses by the fewest dollars?")
df = load()
tabs = st.tabs(["1 · Raw data", "2 · One model", "3 · Compare", "4 · Value a flat", "Prompts"])
with tabs[0]:
    st.caption("Synthetic data built for training. These are not HDB transaction records.")
    st.dataframe(df.head(100), width="stretch")
    st.plotly_chart(px.scatter(df.sample(1500, random_state=0), x="floor_area_sqm", y="resale_price_sgd", color="town"), width="stretch")
alpha = st.sidebar.select_slider("Regularisation strength (Ridge / Lasso)", [0.1, 1.0, 10.0, 100.0], 1.0)
with tabs[1]:
    name = st.selectbox("Algorithm", list(models(1)))
    _, s, y, p = fit(name, alpha)
    a, b, c, d = st.columns(4); a.metric("Test MAE", f"S$ {s['test_MAE']:,.0f}"); b.metric("Test RMSE", f"S$ {s['test_RMSE']:,.0f}"); c.metric("Test R²", f"{s['test_R2']:.3f}"); d.metric("Train MAE", f"S$ {s['train_MAE']:,.0f}")
    l, r = st.columns(2)
    l.plotly_chart(px.scatter(x=y, y=p, labels=dict(x="actual", y="predicted"), title="Actual vs predicted", opacity=.4), width="stretch")
    r.plotly_chart(px.scatter(x=p, y=y - p, labels=dict(x="predicted", y="residual"), title="Residuals: look for a pattern", opacity=.4), width="stretch")
with tabs[2]:
    res = pd.DataFrame([dict(algorithm=n, **fit(n, alpha)[1]) for n in models(1)]).set_index("algorithm")
    st.dataframe(res.style.format("{:,.0f}", subset=[c for c in res.columns if "R2" not in c]).format("{:.3f}", subset=["train_R2", "test_R2"]), width="stretch")
    st.plotly_chart(px.bar(res[["train_MAE", "test_MAE"]], barmode="group", title="A big train-test gap means memorising"), width="stretch")
with tabs[3]:
    a, b, c = st.columns(3)
    row = dict(town=a.selectbox("Town", sorted(df.town.unique())), flat_type=b.selectbox("Flat type", sorted(df.flat_type.unique())),
               floor_area_sqm=c.number_input("Floor area (sqm)", 55, 170, 93), storey=a.slider("Storey", 1, 40, 10),
               lease_remaining_years=b.slider("Lease left (years)", 45, 95, 75), distance_to_mrt_km=c.slider("Distance to MRT (km)", 0.0, 3.0, 0.6))
    st.dataframe(pd.DataFrame([{n: fit(n, alpha)[0].predict(pd.DataFrame([row]))[0] for n in models(1)}]).T.rename(columns={0: "predicted S$"}).style.format("{:,.0f}"))
with tabs[4]:
    st.markdown((HERE / "PROMPTS.md").read_text())
