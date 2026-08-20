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

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
def run():
    df=pd.read_csv(DATA/"financial_features.csv"); X=df.drop(columns="customer_id"); z=StandardScaler().fit_transform(X)
    full=PCA().fit(z); ind=full.explained_variance_ratio_; cum=np.cumsum(ind); ncomp=int(np.argmax(cum>=.85)+1)
    pd.DataFrame({"component":np.arange(1,len(ind)+1),"individual":ind,"cumulative":cum}).to_csv(OUT/"explained_variance.csv",index=False)
    pca=PCA(n_components=ncomp).fit(z); scores=pca.transform(z); pd.DataFrame(scores,columns=[f"PC{i+1}" for i in range(ncomp)]).assign(customer_id=df.customer_id.values).to_csv(OUT/"pca_scores.csv",index=False)
    load=pd.DataFrame(pca.components_.T,index=X.columns,columns=[f"PC{i+1}" for i in range(ncomp)]); load.to_csv(OUT/"loadings.csv")
    summary=[]
    for c in load.columns:
        for f in load[c].abs().nlargest(3).index: summary.append({"component":c,"feature":f,"loading":load.loc[f,c]})
    pd.DataFrame(summary).to_csv(OUT/"top_loadings.csv",index=False)
    lf=KMeans(n_clusters=4,n_init="auto",random_state=42).fit_predict(z); lp=KMeans(n_clusters=4,n_init="auto",random_state=42).fit_predict(scores)
    pd.DataFrame([{"space":"full","silhouette":silhouette_score(z,lf)},{"space":"pca","silhouette":silhouette_score(scores,lp),"agreement_ari":adjusted_rand_score(lf,lp)}]).to_csv(OUT/"clustering_comparison.csv",index=False)
    plt.plot(range(1,len(ind)+1),ind,marker="o"); plt.xlabel("Component"); plt.ylabel("Explained variance"); plt.tight_layout(); plt.savefig(OUT/"scree.png",dpi=150); plt.close()
    plt.plot(range(1,len(cum)+1),cum,marker="o"); plt.axhline(.85,color="red"); plt.tight_layout(); plt.savefig(OUT/"cumulative_variance.png",dpi=150); plt.close()
    plt.imshow(load.values,aspect="auto",cmap="coolwarm",vmin=-1,vmax=1); plt.yticks(range(len(load.index)),load.index); plt.xticks(range(len(load.columns)),load.columns); plt.colorbar(); plt.tight_layout(); plt.savefig(OUT/"loading_heatmap.png",dpi=150); plt.close()
    plt.scatter(scores[:,0],scores[:,1],c=lp,cmap="viridis",s=10); plt.xlabel("PC1"); plt.ylabel("PC2"); plt.tight_layout(); plt.savefig(OUT/"pc_segments.png",dpi=150); plt.close(); assert cum[ncomp-1]>=.85
if __name__ == "__main__": run()
