# Lab 6: Regression Diagnostics and Regularisation

## Goal

Use Ridge, Lasso, and Elastic Net with cross-validation to stabilise a financial-spend model and interpret residual evidence rather than relying on one score.

## Alignment

- Objective: LO3 · A3/A4 · K2/K3 — diagnose bias, variance, multicollinearity, and unstable coefficients
- Dataset: `data/monthly_spend.csv`
- Deliverable: Cross-validation summary, coefficient paths, residual diagnostics, stability analysis, and a model recommendation
- Tools: Python, pandas, scikit-learn, matplotlib, approved AI coding assistant
- Suggested time: 75 minutes

## Scenario

You are working in a financial analytics team. The data is synthetic and deliberately designed for training. Treat all identifiers as confidential even though they are mock records. Your result must be reproducible and suitable for a second analyst to review.

## Prompt contract

> Create solution.py to predict next_month_spend_sgd from data/monthly_spend.csv. Use Pipeline(StandardScaler, model) and compare LinearRegression, RidgeCV, LassoCV, and ElasticNetCV with 5-fold cross-validation on the training set. Keep the test set untouched until the final comparison. Save CV metrics, hold-out MAE/RMSE/R2, coefficient table, coefficient plot, residual-vs-predicted plot, and residual histogram. Add assertions that preprocessing is inside each pipeline and all outputs are finite.

## Step-by-step

1. Install requirements and inspect feature correlations.

   ```bash
   python3 -m pip install -r requirements.txt
   python3 -c "import pandas as pd; d=pd.read_csv('data/monthly_spend.csv'); print(d.select_dtypes('number').corr().round(2).to_string())"
   ```
2. Generate starter.py and identify where scaling occurs relative to cross-validation.
3. Run the draft and capture warnings and convergence messages.

   ```bash
   python3 starter.py
   ```
4. Inspect coefficient magnitude and sign across regularised models.
5. Refine the prompt to address only observed leakage, convergence, or plotting defects.
6. Run the corrected solution and test suite.

   ```bash
   python3 solution.py
   python3 test_lab.py
   ```
7. Compare cross-validation variance with hold-out performance; note any mismatch.
8. Write evidence/recommendation.md naming the preferred model and one monitoring trigger.

## Acceptance criteria

Scaling occurs within each pipeline, cross-validation never touches the test set, all four models are compared, diagnostic plots exist, and the recommendation cites both performance and coefficient stability.

## Evidence to retain

- The final prompt and each evidence-led refinement.
- The exact error or failed test that triggered a change.
- Console output from `python3 solution.py` and `python3 -m pytest -q`.
- The generated metrics, charts, model files, and written interpretation.
- One limitation and one human-review control.

## Troubleshooting

- Run commands from this lab folder so relative paths resolve correctly.
- If imports fail, activate `.venv` and reinstall `requirements.txt`.
- Read the full traceback; give the AI the exact error and ask for the smallest correction.
- Never weaken or delete an assertion merely to make a test pass.
- If a metric looks implausibly strong, inspect leakage and split logic before changing the model.
