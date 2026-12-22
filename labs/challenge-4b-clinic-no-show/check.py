"""Check that predictions.csv is complete and well formed. Run: python3 check.py"""
import sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).parent
COLUMNS = ('appointment_id', 'no_show_probability')
SCORE_FILE = 'appointments_to_score.csv'
p = HERE / "predictions.csv"
if not p.exists():
    sys.exit("No predictions.csv yet. Ask your AI assistant to write it next to this script.")
out = pd.read_csv(p)
problems = []
missing = [c for c in COLUMNS if c not in out.columns]
if missing:
    problems.append(f"missing columns: {missing}")
elif SCORE_FILE:
    src = pd.read_csv(HERE / "data" / SCORE_FILE)
    key = COLUMNS[0]
    if len(out) != len(src):
        problems.append(f"expected {len(src)} rows, found {len(out)}")
    if set(out[key]) != set(src[key]):
        problems.append(f"{key} values do not match data/{SCORE_FILE}")
    if out[key].duplicated().any():
        problems.append("duplicate ids")
if out.isna().any().any():
    problems.append("blank values")
for c in COLUMNS[1:]:
    if c.endswith("probability") and c in out and not out[c].between(0, 1).all():
        problems.append(f"{c} must be between 0 and 1")
sys.exit("FAIL: " + "; ".join(problems) if problems else 0) if problems else print("PASS: predictions.csv is well formed. Now defend your numbers to your trainer.")
