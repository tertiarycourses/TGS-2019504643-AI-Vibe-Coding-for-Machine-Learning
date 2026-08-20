#!/usr/bin/env python3
from pathlib import Path
import joblib, pandas as pd
R=Path(__file__).parent; p=joblib.load(R/"models/default_pipeline.joblib"); d=pd.read_csv(R/"data/new_applicants.csv"); d=d.drop(columns=["customer_id"],errors="ignore"); print(p.predict_proba(d)[:,1])
