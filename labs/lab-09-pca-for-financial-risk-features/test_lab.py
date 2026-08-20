from pathlib import Path
import pandas as pd, subprocess, sys
ROOT=Path(__file__).parent
def test_lab():
    subprocess.run([sys.executable,"solution.py"],cwd=ROOT,check=True); v=pd.read_csv(ROOT/"output/explained_variance.csv"); n=(v.cumulative<.85).sum()+1; assert v.iloc[n-1].cumulative>=.85; assert (ROOT/"output/loadings.csv").exists()
