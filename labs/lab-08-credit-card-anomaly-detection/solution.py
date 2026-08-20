from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

LAB = Path(__file__).resolve().parent
DATA = LAB / "data"
OUT = LAB / "output"
MODELS = LAB / "models"
OUT.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
def run():
    df=pd.read_csv(DATA/"card_anomalies.csv"); prohibited=["transaction_id","customer_id","confirmed_fraud"]; X=df.drop(columns=prohibited)
    num=X.select_dtypes("number").columns.tolist(); cat=[c for c in X.columns if c not in num]
    prep=ColumnTransformer([("num",StandardScaler(),num),("cat",OneHotEncoder(handle_unknown="ignore",sparse_output=False),cat)]); z=prep.fit_transform(X)
    iso=IsolationForest(n_estimators=300,contamination=.03,random_state=42); iso.fit(z); score=-iso.score_samples(z)
    q=df.copy(); q["anomaly_score"]=score; q["anomaly_rank"]=pd.Series(score).rank(ascending=False,method="first").astype(int)
    aq=q.amount_sgd.quantile(.97); dq=q.distance_from_home_km.quantile(.97); vq=q.transactions_1h.quantile(.97)
    def reasons(r):
        x=[]
        if r.amount_sgd>=aq:x.append("high amount")
        if r.distance_from_home_km>=dq:x.append("far from home")
        if r.transactions_1h>=vq:x.append("high velocity")
        if r.hour<5:x.append("night use")
        if r.device_age_days<3:x.append("new device")
        return "; ".join(x) or "multivariate pattern"
    q["reason_codes"]=q.apply(reasons,axis=1); q=q.sort_values("anomaly_score",ascending=False); q.to_csv(OUT/"anomaly_queue.csv",index=False)
    rows=[]
    for pct in [.01,.03,.05]:
        top=q.head(max(1,int(len(q)*pct))); rows.append({"review_share":pct,"cases":len(top),"confirmed_fraud_recall":top.confirmed_fraud.sum()/max(1,q.confirmed_fraud.sum()),"precision_for_retrospective_review":top.confirmed_fraud.mean()})
    pd.DataFrame(rows).to_csv(OUT/"review_scenarios.csv",index=False)
    plt.hist(score,bins=40,color="#1F6FEB"); plt.xlabel("Anomaly score (higher = more unusual)"); plt.tight_layout(); plt.savefig(OUT/"score_distribution.png",dpi=150); plt.close()
    assert np.isfinite(score).all() and set(prohibited).isdisjoint(X.columns)
if __name__ == "__main__": run()
