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

def run():
    df = pd.read_csv(DATA / "transactions_clean.csv", parse_dates=["transaction_time"])
    df["is_weekend"] = df.transaction_time.dt.dayofweek.ge(5)
    df["is_international"] = df.country.ne("SG")
    df["is_declined"] = df.status.eq("declined")
    df["is_night"] = df.transaction_time.dt.hour.lt(6)
    g = df.groupby("customer_id", as_index=False).agg(
        transaction_count=("transaction_id","count"), total_spend_sgd=("amount_sgd","sum"),
        average_ticket_sgd=("amount_sgd","mean"), weekend_share=("is_weekend","mean"),
        international_share=("is_international","mean"), decline_rate=("is_declined","mean"),
        night_txn_share=("is_night","mean"), category_diversity=("merchant_category","nunique"),
        first_txn=("transaction_time","min"), last_txn=("transaction_time","max"))
    g["days_active"] = (g.last_txn-g.first_txn).dt.days.add(1).clip(lower=1)
    g = g.drop(columns=["first_txn","last_txn"])
    assert g.customer_id.is_unique and np.isfinite(g.select_dtypes("number")).all().all()
    assert abs(g.total_spend_sgd.sum()-df.amount_sgd.sum()) < .01
    g.to_csv(OUT/"customer_features.csv", index=False)
    g.describe().T.to_csv(OUT/"eda_summary.csv")
    plots=[("total_spend_sgd","Total spend (SGD)"),("average_ticket_sgd","Average ticket (SGD)"),("international_share","International share"),("decline_rate","Decline rate")]
    for col,label in plots:
        plt.figure(figsize=(7,4)); plt.hist(g[col], bins=25, color="#1F6FEB"); plt.title(label); plt.xlabel(label); plt.ylabel("Customers"); plt.tight_layout(); plt.savefig(OUT/f"{col}.png", dpi=150); plt.close()
if __name__ == "__main__": run()
