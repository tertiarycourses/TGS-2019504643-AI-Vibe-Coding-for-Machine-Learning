from pathlib import Path
import pandas as pd, subprocess, sys
ROOT=Path(__file__).parent
def test_lab():
    subprocess.run([sys.executable,"solution.py"],cwd=ROOT,check=True); s=pd.read_csv(ROOT/"output/customer_segments.csv"); src=pd.read_csv(ROOT/"data/customer_segmentation.csv")
    assert len(s)==len(src) and s.customer_id.is_unique and s.segment.nunique()>=2
