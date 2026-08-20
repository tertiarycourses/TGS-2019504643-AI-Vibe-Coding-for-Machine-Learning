#!/usr/bin/env python3
from pathlib import Path
import joblib, numpy as np, pandas as pd
R=Path(__file__).parent; p=joblib.load(R/"models/loss_pipeline.joblib"); d=pd.read_csv(R/"data/new_loans.csv").drop(columns="loan_id",errors="ignore"); print(np.maximum(0,p.predict(d)))
