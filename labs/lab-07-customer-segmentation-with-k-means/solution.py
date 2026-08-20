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
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.decomposition import PCA
def run():
    df=pd.read_csv(DATA/"customer_segmentation.csv"); X=df.drop(columns="customer_id"); z=StandardScaler().fit_transform(X)
    rows=[]
    for k in range(2,7):
        base=KMeans(n_clusters=k,n_init="auto",random_state=42).fit(z); st=[]
        for seed in [7,19,42,73]: st.append(adjusted_rand_score(base.labels_,KMeans(n_clusters=k,n_init="auto",random_state=seed).fit_predict(z)))
        rows.append({"k":k,"inertia":base.inertia_,"silhouette":silhouette_score(z,base.labels_),"stability":np.mean(st)})
    ev=pd.DataFrame(rows); ev.to_csv(OUT/"k_selection.csv",index=False); best=int(ev.sort_values(["silhouette","stability"],ascending=False).iloc[0].k)
    km=KMeans(n_clusters=best,n_init="auto",random_state=42); labels=km.fit_predict(z); out=df[["customer_id"]].copy(); out["segment"]=labels; out.to_csv(OUT/"customer_segments.csv",index=False)
    prof=df.drop(columns="customer_id").assign(segment=labels).groupby("segment").mean(); prof["customers"]=pd.Series(labels).value_counts().sort_index(); prof.to_csv(OUT/"segment_profiles.csv")
    pc=PCA(n_components=2,random_state=42).fit_transform(z); plt.scatter(pc[:,0],pc[:,1],c=labels,cmap="viridis",s=10); plt.xlabel("PC1"); plt.ylabel("PC2"); plt.tight_layout(); plt.savefig(OUT/"segment_pca.png",dpi=150); plt.close()
    plt.plot(ev.k,ev.silhouette,marker="o"); plt.xlabel("K"); plt.ylabel("Silhouette"); plt.tight_layout(); plt.savefig(OUT/"silhouette_by_k.png",dpi=150); plt.close()
    plt.plot(ev.k,ev.inertia,marker="o"); plt.xlabel("K"); plt.ylabel("Inertia"); plt.tight_layout(); plt.savefig(OUT/"inertia_by_k.png",dpi=150); plt.close()
    (OUT/"segment_actions.md").write_text("# Segment Actions\n\nUse segment_profiles.csv to name each cluster from measured values. Labels are analyst interpretations, not model truth.\n")
if __name__ == "__main__": run()
