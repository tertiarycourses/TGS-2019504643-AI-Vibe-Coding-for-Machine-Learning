from pathlib import Path
import json, subprocess, sys
ROOT=Path(__file__).parent
def test_lab():
    subprocess.run([sys.executable,"main.py"],cwd=ROOT,check=True); m=json.loads((ROOT/"output/manifest.json").read_text()); assert m["source_rows"]>1000; assert len(m["files"])>=10
    assert all((ROOT/p).exists() for p in m["files"])
