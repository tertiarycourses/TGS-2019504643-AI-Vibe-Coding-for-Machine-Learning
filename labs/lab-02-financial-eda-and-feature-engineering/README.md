# Lab 2: Financial EDA and Feature Engineering

## Goal

Generate a feature-engineering workflow that aggregates transaction behaviour by customer, visualises spending patterns, and protects against divide-by-zero and leakage.

## Alignment

- Objective: LO1 · A1/A2 · K1/K4 — use pandas to turn raw transactions into decision-ready features
- Dataset: `data/transactions_clean.csv`
- Deliverable: A customer-level feature table, descriptive-statistics CSV, four charts, and an evidence-led analytical note
- Tools: Python, pandas, numpy, matplotlib, seaborn, approved AI coding assistant
- Suggested time: 70 minutes

## Scenario

You are working in a financial analytics team. The data is synthetic and deliberately designed for training. Treat all identifiers as confidential even though they are mock records. Your result must be reproducible and suitable for a second analyst to review.

## Prompt contract

> Create solution.py for a Singapore card portfolio. Read data/transactions_clean.csv. Produce one row per customer with transaction_count, total_spend_sgd, average_ticket_sgd, weekend_share, international_share, decline_rate, night_txn_share, category_diversity, and days_active. Save output/customer_features.csv and output/eda_summary.csv. Create four labelled PNG charts. Add assertions for grain, finite values, and total-spend reconciliation. Explain every business assumption in comments and never use the target fraud_flag as an input feature.

## Step-by-step

1. Activate the environment and install dependencies.

   ```bash
   source .venv/bin/activate || python3 -m venv .venv
   python3 -m pip install -r requirements.txt
   ```
2. Confirm the transaction grain and identify candidate leakage fields.

   ```bash
   python3 -c "import pandas as pd; d=pd.read_csv('data/transactions_clean.csv'); print(d.columns.tolist()); print(d.transaction_id.nunique(), len(d))"
   ```
3. Give the prompt contract to the AI assistant and save the unmodified first draft as starter.py.
4. Review every groupby aggregation and ratio denominator; add notes to evidence/review.md before running code.
5. Run the first draft and inspect the output grain and missing/infinite values.

   ```bash
   python3 starter.py
   ```
6. Refine the prompt only where evidence shows a defect, then save the improved code as solution.py.
7. Execute the solution and test suite.

   ```bash
   python3 solution.py
   python3 test_lab.py
   ```
8. Reconcile aggregated total spend with the source file and inspect the four charts.

   ```bash
   python3 -c "import pandas as pd; s=pd.read_csv('data/transactions_clean.csv'); f=pd.read_csv('output/customer_features.csv'); print(s.amount_sgd.sum(), f.total_spend_sgd.sum())"
   ```
9. Write three findings and one caution in evidence/analysis.md; distinguish observation from inference.

## Acceptance criteria

The customer feature table has one unique row per customer, no target leakage, no NaN/inf values, total spend reconciles to source within one cent, and all four charts are created.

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
