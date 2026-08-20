# Lab 5: Loan Loss Regression

## Goal

Generate a regression workflow that predicts expected loan loss in SGD and compares transparent and nonlinear models against a baseline.

## Alignment

- Objective: LO3 · A1/A2 · K2/K3 — select, train, and evaluate regression models for expected loss
- Dataset: `data/loan_losses.csv`
- Deliverable: A baseline comparison, fitted model, hold-out predictions, residual plots, segment-error table, and model card
- Tools: Python, pandas, scikit-learn, matplotlib, joblib, approved AI coding assistant
- Suggested time: 90 minutes

## Scenario

You are working in a financial analytics team. The data is synthetic and deliberately designed for training. Treat all identifiers as confidential even though they are mock records. Your result must be reproducible and suitable for a second analyst to review.

## Prompt contract

> Build solution.py to predict expected_loss_sgd from data/loan_losses.csv. Exclude loan_id and post_outcome_recovery_sgd. Use train_test_split(random_state=42), a ColumnTransformer, and Pipelines. Compare DummyRegressor(strategy='median'), LinearRegression, RidgeCV, and RandomForestRegressor. Report MAE, RMSE, and R2 on held-out data. Produce actual-vs-predicted and residual plots plus MAE by product_type. Select the model using hold-out MAE but discuss explainability and segment error. Save the complete pipeline and model_card.md.

## Step-by-step

1. Install requirements and inspect the target distribution and post-outcome leakage field.

   ```bash
   python3 -m pip install -r requirements.txt
   python3 -c "import pandas as pd; d=pd.read_csv('data/loan_losses.csv'); print(d.expected_loss_sgd.describe()); print(d[['expected_loss_sgd','post_outcome_recovery_sgd']].corr())"
   ```
2. Record the deployment-time feature boundary in evidence/review.md.
3. Generate starter.py from the prompt contract and inspect preprocessing and baseline logic.
4. Run the draft and capture the metric table.

   ```bash
   python3 starter.py
   ```
5. Check residual plots for structure and error by product_type for uneven performance.
6. Refine only evidenced defects and save solution.py.
7. Run the solution and automated tests.

   ```bash
   python3 solution.py
   python3 test_lab.py
   ```
8. Reload the pipeline and score new_loans.csv.

   ```bash
   python3 score_new.py
   ```
9. Complete output/model_card.md with intended use, data, metrics, limitations, and human review.

## Acceptance criteria

The selected model beats the median baseline MAE, leakage fields are excluded, required plots and segment errors exist, predictions are finite and non-negative after business-rule handling, and the pipeline reloads successfully.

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
