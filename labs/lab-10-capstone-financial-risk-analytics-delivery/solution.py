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

import hashlib, platform
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, mean_absolute_error, silhouette_score
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run():
    df=pd.read_csv(DATA/"portfolio_capstone.csv"); source_rows=len(df); assert df.customer_id.is_unique
    quality={"rows":source_rows,"duplicate_ids":int(df.customer_id.duplicated().sum()),"missing_by_column":df.isna().sum().to_dict()}; (OUT/"quality_report.json").write_text(json.dumps(quality,indent=2))
    features=["age","income_sgd","credit_utilisation","debt_to_income","late_payments_12m","employment_years","product_type","region","monthly_spend_sgd","digital_engagement","transactions_30d"]
    X=df[features]; y=df.default_90d; num=X.select_dtypes("number").columns.tolist(); cat=[c for c in X.columns if c not in num]
    prep=ColumnTransformer([("num",Pipeline([("imp",SimpleImputer(strategy="median")),("scale",StandardScaler())]),num),("cat",OneHotEncoder(handle_unknown="ignore"),cat)])
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,stratify=y,random_state=42); clf=Pipeline([("prep",prep),("model",LogisticRegression(max_iter=1200,class_weight="balanced",random_state=42))]); clf.fit(Xtr,ytr); prob=clf.predict_proba(Xte)[:,1]; joblib.dump(clf,MODELS/"default_pipeline.joblib")
    reg_features=[c for c in features if c not in ["product_type","region"]]; Xr=df[reg_features]; yr=df.expected_loss_sgd; xrtr,xrte,yrtr,yrte=train_test_split(Xr,yr,test_size=.25,random_state=42); reg=Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler()),("model",Ridge(alpha=10))]); reg.fit(xrtr,yrtr); pred=np.maximum(0,reg.predict(xrte)); joblib.dump(reg,MODELS/"loss_pipeline.joblib")
    uns=df[["credit_utilisation","debt_to_income","late_payments_12m","monthly_spend_sgd","digital_engagement","transactions_30d"]]; z=Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())]).fit_transform(uns); labels=KMeans(n_clusters=4,n_init="auto",random_state=42).fit_predict(z); anomaly=-IsolationForest(contamination=.03,random_state=42).fit(z).score_samples(z); pca=PCA().fit(z)
    metrics={"classification_roc_auc":roc_auc_score(yte,prob),"regression_mae_sgd":mean_absolute_error(yrte,pred),"segmentation_silhouette":silhouette_score(z,labels),"pca_first_two_variance":float(pca.explained_variance_ratio_[:2].sum())}; (OUT/"metrics.json").write_text(json.dumps(metrics,indent=2))
    scored=pd.DataFrame({"customer_id":df.customer_id,"segment":labels,"anomaly_score":anomaly}); scored.to_csv(OUT/"portfolio_scores.csv",index=False)
    plt.hist(prob,bins=30); plt.xlabel("Default probability"); plt.tight_layout(); (OUT/"charts").mkdir(exist_ok=True); plt.savefig(OUT/"charts/default_probability.png",dpi=150); plt.close()
    (OUT/"executive_summary.md").write_text("# Executive Summary\n\n1. Prioritise high default probabilities for credit review.\n2. Use expected loss for portfolio provisioning support.\n3. Profile segments before assigning actions.\n4. Treat anomaly scores as review priorities, never proof of fraud.\n\nLimitations: synthetic data, no causal claims, human review required.\n")
    for name in ["classification","regression","segmentation","anomaly","pca"]: (OUT/f"model_card_{name}.md").write_text(f"# {name.title()} Model Card\n\nSynthetic training exercise. Human review and drift monitoring required.\n")
    files=[p for p in OUT.rglob("*") if p.is_file() and p.name!="manifest.json"]+[p for p in MODELS.rglob("*") if p.is_file()]
    manifest={"source_rows":source_rows,"prompt_version":"v13-capstone","python":platform.python_version(),"files":{str(p.relative_to(LAB)):sha(p) for p in files}}
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2)); print(json.dumps(metrics,indent=2))
if __name__ == "__main__": run()
