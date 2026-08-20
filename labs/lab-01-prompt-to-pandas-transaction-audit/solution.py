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
    df = pd.read_csv(DATA / "transactions_dirty.csv", dtype=str)
    before = len(df)
    dup = int(df.duplicated("transaction_id").sum())
    df["transaction_time"] = pd.to_datetime(df["transaction_time"], errors="coerce")
    raw_amount = df["amount_sgd"].str.replace(r"[^0-9.\-]", "", regex=True)
    df["amount_sgd"] = pd.to_numeric(raw_amount, errors="coerce")
    df["merchant_category"] = df["merchant_category"].str.strip().str.lower().str.replace(r"\s+", "_", regex=True)
    now = pd.Timestamp("2026-08-20")
    defects = {
        "duplicate_transaction_id": dup,
        "missing_customer_id": int(df["customer_id"].isna().sum()),
        "invalid_amount": int((df["amount_sgd"].isna() | (df["amount_sgd"] <= 0)).sum()),
        "invalid_or_future_time": int((df["transaction_time"].isna() | (df["transaction_time"] > now)).sum()),
    }
    df = df.drop_duplicates("transaction_id")
    good = df["customer_id"].notna() & df["amount_sgd"].gt(0) & df["transaction_time"].notna() & df["transaction_time"].le(now)
    df = df.loc[good].copy().sort_values("transaction_time")
    assert df.transaction_id.is_unique and df.amount_sgd.gt(0).all()
    assert df.transaction_time.le(now).all() and df.customer_id.notna().all()
    df.to_csv(OUT / "transactions_clean.csv", index=False)
    report = {"before_rows": before, "after_rows": len(df), "removed_rows": before-len(df), "defects": defects}
    (OUT / "quality_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
if __name__ == "__main__": run()
