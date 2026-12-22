# Demo 1C: Resale flat prices: compare regressions

Topic 1 · about 15 minutes

A property adviser wants a first price estimate for a resale flat. The data is synthetic and built for training.

## What this shows

Linear regression, Ridge (L2), Lasso (L1), trees and ensembles; MAE, RMSE and R²; residual plots.

## Raw data

- [`data/resale_flats.csv`](data/resale_flats.csv): 5,000 flats: town, flat type, floor area, storey, lease remaining, distance to MRT, resale price.

## Run it

```bash
cd labs/demo-1c-hdb-price-regression
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Your browser opens at http://localhost:8501.

## Try this

1. Tab 2: linear regression. Read MAE in dollars, then look at the residual plot for a curve.
2. Tab 3: compare all six. Which one has the biggest train-test gap?
3. Raise the regularisation strength in the sidebar and watch Ridge and Lasso.
4. Tab 4: value one flat. How far apart are the six estimates?

## Rebuild it yourself

[PROMPTS.md](PROMPTS.md) holds the prompts that describe this app. Use them in your AI coding assistant in an empty folder with a copy of `data/`, then compare what you get with `app.py`. Read the code before you trust a number.

All data is synthetic and built for training.
