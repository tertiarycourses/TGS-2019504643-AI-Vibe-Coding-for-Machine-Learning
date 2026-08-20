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

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, precision_recall_curve, roc_curve
def run():
    df=pd.read_csv(DATA/"card_fraud.csv"); y=df.pop("fraud_flag"); amounts=df["amount_sgd"].copy(); X=df.drop(columns="transaction_id")
    Xdev,Xte,ydev,yte,adev,ate=train_test_split(X,y,amounts,test_size=.2,stratify=y,random_state=42)
    Xtr,Xval,ytr,yval,atr,aval=train_test_split(Xdev,ydev,adev,test_size=.25,stratify=ydev,random_state=42)
    num=X.select_dtypes("number").columns.tolist(); cat=[c for c in X.columns if c not in num]
    prep=ColumnTransformer([("num",StandardScaler(),num),("cat",OneHotEncoder(handle_unknown="ignore"),cat)])
    pipe=Pipeline([("prep",prep),("model",LogisticRegression(max_iter=1200,class_weight="balanced",random_state=42))]); pipe.fit(Xtr,ytr)
    pv=pipe.predict_proba(Xval)[:,1]; rows=[]
    for th in np.arange(.05,1,.05):
        pred=(pv>=th).astype(int); tn,fp,fn,tp=confusion_matrix(yval,pred).ravel(); cost=float(aval[(yval==1)&(pred==0)].sum()+8*fp)
        rows.append({"threshold":round(float(th),2),"tn":tn,"fp":fp,"fn":fn,"tp":tp,"precision":precision_score(yval,pred,zero_division=0),"recall":recall_score(yval,pred),"f1":f1_score(yval,pred),"alerts":int(pred.sum()),"indicative_cost_sgd":cost})
    tab=pd.DataFrame(rows); th=float(tab.loc[tab.indicative_cost_sgd.idxmin(),"threshold"]); tab.to_csv(OUT/"threshold_analysis.csv",index=False)
    pt=pipe.predict_proba(Xte)[:,1]; pred=(pt>=th).astype(int); tn,fp,fn,tp=confusion_matrix(yte,pred).ravel()
    metrics={"selected_threshold":th,"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp),"precision":precision_score(yte,pred,zero_division=0),"recall":recall_score(yte,pred),"f1":f1_score(yte,pred),"roc_auc":roc_auc_score(yte,pt),"pr_auc":average_precision_score(yte,pt),"missed_fraud_value_sgd":float(ate[(yte==1)&(pred==0)].sum())}
    (OUT/"final_metrics.json").write_text(json.dumps(metrics,indent=2)); pd.DataFrame({"probability":pt,"prediction":pred,"actual":yte,"amount_sgd":ate}).to_csv(OUT/"scored_test.csv",index=False)
    plt.figure(figsize=(7,4)); plt.plot(tab.threshold,tab.indicative_cost_sgd,color="#7C3AED"); plt.xlabel("Threshold"); plt.ylabel("Indicative cost (SGD)"); plt.tight_layout(); plt.savefig(OUT/"cost_curve.png",dpi=150); plt.close()
    pr,re,_=precision_recall_curve(yte,pt); plt.plot(re,pr); plt.xlabel("Recall"); plt.ylabel("Precision"); plt.tight_layout(); plt.savefig(OUT/"pr_curve.png",dpi=150); plt.close()
    fpr,tpr,_=roc_curve(yte,pt); plt.plot(fpr,tpr); plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.tight_layout(); plt.savefig(OUT/"roc_curve.png",dpi=150); plt.close()
if __name__ == "__main__": run()
