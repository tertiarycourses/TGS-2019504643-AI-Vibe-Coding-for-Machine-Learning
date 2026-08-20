# Lab 1: Prompt-to-Pandas Transaction Audit

## Goal

Use a prompt contract to generate and validate a pandas script that profiles a synthetic credit-card transaction file, repairs data types, flags defects, and produces an auditable summary.

## Alignment

- Objective: LO1 · A1/A2 · K1/K4 — specify, generate, test, and refine a pandas data-quality workflow
- Dataset: `data/transactions_dirty.csv`
- Deliverable: A reproducible transaction audit with cleaned CSV, JSON quality report, console reconciliation, and prompt history
- Tools: Python 3.11+, pandas, numpy, VS Code or Jupyter, an approved AI coding assistant
- Suggested time: 70 minutes

## Scenario

You are working in a financial analytics team. The data is synthetic and deliberately designed for training. Treat all identifiers as confidential even though they are mock records. Your result must be reproducible and suitable for a second analyst to review.

## Prompt contract

> Act as a senior financial data analyst. Create a Python script named solution.py that reads data/transactions_dirty.csv with pandas; parses transaction_time; normalises merchant_category; coerces amount_sgd to numeric; removes duplicate transaction_id values; flags missing customer_id, non-positive amounts, and future timestamps; writes output/transactions_clean.csv and output/quality_report.json. Add schema assertions, print before/after row counts, and do not invent replacement values for missing identifiers.

## Step-by-step

1. Open the lab folder and create an isolated environment.

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. Install the pinned lab dependencies.

   ```bash
   python3 -m pip install -r requirements.txt
   ```
3. Read README.md, PROMPT.md, and the first 10 rows before asking the AI to write code.

   ```bash
   python3 -c "import pandas as pd; print(pd.read_csv('data/transactions_dirty.csv').head(10).to_string())"
   ```
4. Paste the prompt contract into your approved AI coding assistant and save the first response as starter.py without executing it yet.
5. Review the generated code for input/output paths, destructive operations, invented values, and missing assertions; record findings in evidence/review.md.
6. Run the starter script and capture any error verbatim.

   ```bash
   python3 starter.py
   ```
7. Refine the prompt with the observed error and request the smallest correction; place the corrected code in solution.py.
8. Run the solution and the automated acceptance test.

   ```bash
   python3 solution.py
   python3 test_lab.py
   ```
9. Open output/quality_report.json and reconcile its before/after counts to the cleaned CSV.

   ```bash
   python3 -c "import json,pandas as pd; print(json.load(open('output/quality_report.json'))); print(pd.read_csv('output/transactions_clean.csv').shape)"
   ```
10. Complete evidence/checklist.md with the prompt, defect counts, test result, and one limitation.

## Acceptance criteria

test_lab.py passes; the cleaned output contains unique transaction IDs, parsed dates, numeric positive amounts, no future timestamps, and a quality report whose row counts reconcile exactly.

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
