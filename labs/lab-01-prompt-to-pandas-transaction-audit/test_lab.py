from pathlib import Path
import json, pandas as pd, subprocess, sys
ROOT=Path(__file__).parent
def test_lab():
    subprocess.run([sys.executable,"solution.py"],cwd=ROOT,check=True)
    d=pd.read_csv(ROOT/"output/transactions_clean.csv"); r=json.loads((ROOT/"output/quality_report.json").read_text())
    assert d.transaction_id.is_unique and d.customer_id.notna().all() and (d.amount_sgd>0).all()
    assert r["after_rows"]==len(d) and r["before_rows"]-r["removed_rows"]==len(d)
