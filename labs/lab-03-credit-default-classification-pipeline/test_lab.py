from pathlib import Path
import json, joblib, subprocess, sys
ROOT=Path(__file__).parent
def test_lab():
    subprocess.run([sys.executable,"solution.py"],cwd=ROOT,check=True); m=json.loads((ROOT/"output/metrics.json").read_text()); assert max(x["roc_auc"] for x in m["models"].values())>=.68
    assert hasattr(joblib.load(ROOT/"models/default_pipeline.joblib"),"predict_proba")
