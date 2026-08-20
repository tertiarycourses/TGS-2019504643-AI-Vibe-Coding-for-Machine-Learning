from pathlib import Path
import pandas as pd, numpy as np, subprocess, sys
ROOT=Path(__file__).parent
def test_lab():
    subprocess.run([sys.executable,"solution.py"],cwd=ROOT,check=True); q=pd.read_csv(ROOT/"output/anomaly_queue.csv"); assert len(q)==len(pd.read_csv(ROOT/"data/card_anomalies.csv")); assert np.isfinite(q.anomaly_score).all(); assert q.anomaly_score.is_monotonic_decreasing
