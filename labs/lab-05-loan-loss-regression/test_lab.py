from pathlib import Path
import pandas as pd, subprocess, sys
ROOT=Path(__file__).parent
def test_lab():
    subprocess.run([sys.executable,"solution.py"],cwd=ROOT,check=True); m=pd.read_csv(ROOT/"output/model_metrics.csv"); assert m.iloc[0].mae < m.loc[m.model=="median","mae"].iloc[0]
    assert (pd.read_csv(ROOT/"output/scored_test.csv").prediction>=0).all()
