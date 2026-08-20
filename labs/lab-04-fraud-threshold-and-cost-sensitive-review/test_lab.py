from pathlib import Path
import json, pandas as pd, subprocess, sys
ROOT=Path(__file__).parent
def test_lab():
    subprocess.run([sys.executable,"solution.py"],cwd=ROOT,check=True); t=pd.read_csv(ROOT/"output/threshold_analysis.csv"); m=json.loads((ROOT/"output/final_metrics.json").read_text())
    assert ((t.tn+t.fp+t.fn+t.tp)==(t.tn+t.fp+t.fn+t.tp).iloc[0]).all(); assert .05<=m["selected_threshold"]<=.95
