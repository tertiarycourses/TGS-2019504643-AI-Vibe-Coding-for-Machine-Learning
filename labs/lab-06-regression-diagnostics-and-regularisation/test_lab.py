from pathlib import Path
import pandas as pd, subprocess, sys
ROOT=Path(__file__).parent
def test_lab():
    subprocess.run([sys.executable,"solution.py"],cwd=ROOT,check=True); m=pd.read_csv(ROOT/"output/model_metrics.csv"); assert set(m.model)=={"linear","ridge","lasso","elastic_net"}; assert m.notna().all().all()
