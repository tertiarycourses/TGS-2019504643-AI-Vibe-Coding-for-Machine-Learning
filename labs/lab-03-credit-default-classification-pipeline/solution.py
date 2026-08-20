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

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, ConfusionMatrixDisplay, RocCurveDisplay
def run():
    df=pd.read_csv(DATA/"credit_default.csv"); y=df.pop("default_90d")
    X=df.drop(columns=["customer_id","post_outcome_collection_status"])
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,stratify=y,random_state=42)
    num=X.select_dtypes("number").columns.tolist(); cat=[c for c in X.columns if c not in num]
    prep=ColumnTransformer([("num",Pipeline([("imp",SimpleImputer(strategy="median")),("scale",StandardScaler())]),num),("cat",Pipeline([("imp",SimpleImputer(strategy="most_frequent")),("oh",OneHotEncoder(handle_unknown="ignore"))]),cat)])
    models={"logistic":LogisticRegression(max_iter=1500,class_weight="balanced",random_state=42),"random_forest":RandomForestClassifier(n_estimators=260,min_samples_leaf=4,class_weight="balanced",random_state=42,n_jobs=-1)}
    results={}; fitted={}
    for name,model in models.items():
        pipe=Pipeline([("prep",prep),("model",model)]); pipe.fit(Xtr,ytr); p=pipe.predict_proba(Xte)[:,1]; pred=(p>=.5).astype(int)
        results[name]={"accuracy":accuracy_score(yte,pred),"precision":precision_score(yte,pred,zero_division=0),"recall":recall_score(yte,pred),"f1":f1_score(yte,pred),"roc_auc":roc_auc_score(yte,p),"pr_auc":average_precision_score(yte,p)}; fitted[name]=(pipe,p,pred)
    best=max(results,key=lambda k:results[k]["roc_auc"]); pipe,p,pred=fitted[best]
    joblib.dump(pipe,MODELS/"default_pipeline.joblib")
    (OUT/"metrics.json").write_text(json.dumps({"best_model":best,"models":results},indent=2))
    pd.DataFrame({"actual":yte,"probability":p,"prediction":pred}).to_csv(OUT/"scored_test.csv",index=False)
    ConfusionMatrixDisplay.from_predictions(yte,pred,cmap="Blues"); plt.tight_layout(); plt.savefig(OUT/"confusion_matrix.png",dpi=150); plt.close()
    RocCurveDisplay.from_predictions(yte,p); plt.tight_layout(); plt.savefig(OUT/"roc_curve.png",dpi=150); plt.close()
    assert results[best]["roc_auc"] >= .68
if __name__ == "__main__": run()
