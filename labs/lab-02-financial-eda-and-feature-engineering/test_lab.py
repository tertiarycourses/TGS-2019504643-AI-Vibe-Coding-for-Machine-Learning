from pathlib import Path
import pandas as pd, numpy as np, subprocess, sys
ROOT=Path(__file__).parent
def test_lab():
    subprocess.run([sys.executable,"solution.py"],cwd=ROOT,check=True); s=pd.read_csv(ROOT/"data/transactions_clean.csv"); f=pd.read_csv(ROOT/"output/customer_features.csv")
    assert f.customer_id.is_unique and np.isfinite(f.select_dtypes("number")).all().all(); assert abs(s.amount_sgd.sum()-f.total_spend_sgd.sum())<.01
    assert len(list((ROOT/"output").glob("*.png")))==4
