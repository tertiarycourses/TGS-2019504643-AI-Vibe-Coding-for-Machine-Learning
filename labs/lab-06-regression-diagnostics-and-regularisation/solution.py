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

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV, ElasticNetCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
def run():
    df=pd.read_csv(DATA/"monthly_spend.csv"); y=df.pop("next_month_spend_sgd"); X=df.drop(columns="customer_id")
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=42)
    mods={"linear":LinearRegression(),"ridge":RidgeCV(alphas=np.logspace(-3,3,25)),"lasso":LassoCV(cv=5,random_state=42,max_iter=10000),"elastic_net":ElasticNetCV(cv=5,random_state=42,max_iter=10000,l1_ratio=[.2,.5,.8])}
    rows=[]; coefs=[]
    for name,m in mods.items():
        pipe=Pipeline([("scale",StandardScaler()),("model",m)]); cv=-cross_val_score(pipe,Xtr,ytr,cv=5,scoring="neg_mean_absolute_error"); pipe.fit(Xtr,ytr); pred=pipe.predict(Xte)
        rows.append({"model":name,"cv_mae_mean":cv.mean(),"cv_mae_std":cv.std(),"test_mae":mean_absolute_error(yte,pred),"test_rmse":mean_squared_error(yte,pred)**.5,"test_r2":r2_score(yte,pred)})
        for f,c in zip(X.columns,pipe.named_steps["model"].coef_): coefs.append({"model":name,"feature":f,"coefficient":c})
        if name=="ridge":
            plt.scatter(pred,yte-pred,s=10,alpha=.4); plt.axhline(0,color="black"); plt.tight_layout(); plt.savefig(OUT/"residual_vs_predicted.png",dpi=150); plt.close(); plt.hist(yte-pred,bins=30); plt.tight_layout(); plt.savefig(OUT/"residual_histogram.png",dpi=150); plt.close()
    pd.DataFrame(rows).to_csv(OUT/"model_metrics.csv",index=False); c=pd.DataFrame(coefs); c.to_csv(OUT/"coefficients.csv",index=False)
    pivot=c.pivot(index="feature",columns="model",values="coefficient"); pivot.plot(kind="bar",figsize=(9,4)); plt.tight_layout(); plt.savefig(OUT/"coefficient_plot.png",dpi=150); plt.close()
if __name__ == "__main__": run()
