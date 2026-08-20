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
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
def run():
    df=pd.read_csv(DATA/"loan_losses.csv"); y=df.pop("expected_loss_sgd"); X=df.drop(columns=["loan_id","post_outcome_recovery_sgd"])
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=42)
    num=X.select_dtypes("number").columns.tolist(); cat=[c for c in X.columns if c not in num]
    prep=ColumnTransformer([("num",Pipeline([("imp",SimpleImputer(strategy="median")),("scale",StandardScaler())]),num),("cat",OneHotEncoder(handle_unknown="ignore"),cat)])
    mods={"median":DummyRegressor(strategy="median"),"linear":LinearRegression(),"ridge":RidgeCV(alphas=[.1,1,10,100]),"random_forest":RandomForestRegressor(n_estimators=220,min_samples_leaf=3,random_state=42,n_jobs=-1)}
    rows=[]; saved={}
    for name,m in mods.items():
        p=Pipeline([("prep",prep),("model",m)]); p.fit(Xtr,ytr); pred=np.maximum(0,p.predict(Xte)); rows.append({"model":name,"mae":mean_absolute_error(yte,pred),"rmse":mean_squared_error(yte,pred)**.5,"r2":r2_score(yte,pred)}); saved[name]=(p,pred)
    tab=pd.DataFrame(rows).sort_values("mae"); best=tab.iloc[0].model; pipe,pred=saved[best]; tab.to_csv(OUT/"model_metrics.csv",index=False); joblib.dump(pipe,MODELS/"loss_pipeline.joblib")
    scored=Xte.copy(); scored["actual"]=yte; scored["prediction"]=pred; scored["residual"]=yte-pred; scored.to_csv(OUT/"scored_test.csv",index=False)
    scored.groupby("product_type").apply(lambda x: pd.Series({"mae":mean_absolute_error(x.actual,x.prediction),"rows":len(x)}),include_groups=False).to_csv(OUT/"segment_error.csv")
    plt.scatter(yte,pred,s=10,alpha=.45); plt.xlabel("Actual loss (SGD)"); plt.ylabel("Predicted loss (SGD)"); plt.tight_layout(); plt.savefig(OUT/"actual_vs_predicted.png",dpi=150); plt.close()
    plt.scatter(pred,yte-pred,s=10,alpha=.45); plt.axhline(0,color="black"); plt.xlabel("Predicted"); plt.ylabel("Residual"); plt.tight_layout(); plt.savefig(OUT/"residuals.png",dpi=150); plt.close()
    (OUT/"model_card.md").write_text(f"# Model Card\n\nBest model: {best}.\n\nIntended use: analyst support for portfolio loss estimation.\n\nLimitations: synthetic data; requires human review and drift monitoring.\n")
    assert tab.iloc[0].mae < tab.loc[tab.model=="median","mae"].iloc[0]
if __name__ == "__main__": run()
