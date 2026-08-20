# Lab 4: Fraud Threshold and Cost-Sensitive Review

## Goal

Refine a fraud-risk classifier by testing probability thresholds, plotting precision-recall and ROC curves, and translating false positives/negatives into indicative monetary cost.

## Alignment

- Objective: LO2 · A4/A5/A6 · K3/K6 — select and justify a classification threshold using business cost
- Dataset: `data/card_fraud.csv`
- Deliverable: A threshold analysis table, cost curve, chosen operating point, scored transactions, and decision memo
- Tools: Python, pandas, scikit-learn metrics, matplotlib, approved AI coding assistant
- Suggested time: 80 minutes

## Scenario

You are working in a financial analytics team. The data is synthetic and deliberately designed for training. Treat all identifiers as confidential even though they are mock records. Your result must be reproducible and suitable for a second analyst to review.

## Prompt contract

> Create solution.py that trains a leakage-safe fraud classifier on data/card_fraud.csv, then evaluates thresholds from 0.05 to 0.95. For each threshold calculate TP, FP, TN, FN, precision, recall, F1, alerts, and indicative cost where each false negative costs the transaction amount and each false positive costs SGD 8 of review effort. Do not tune on the test set: choose the threshold on a validation split, then report final metrics on an untouched test split. Save threshold_analysis.csv, final_metrics.json, PR/ROC/cost plots, and scored_test.csv.

## Step-by-step

1. Install dependencies and inspect class imbalance and amount distribution.

   ```bash
   python3 -m pip install -r requirements.txt
   python3 -c "import pandas as pd; d=pd.read_csv('data/card_fraud.csv'); print(d.fraud_flag.mean()); print(d.amount_sgd.describe())"
   ```
2. Write down the SGD cost assumptions and which split is allowed to select the threshold.
3. Generate starter.py from the prompt contract.
4. Review the code for test-set threshold tuning and for incorrect confusion-matrix ordering.
5. Run the draft and inspect validation versus test outputs.

   ```bash
   python3 starter.py
   ```
6. Refine the prompt with the exact defect; save the corrected solution.py.
7. Run the solution and acceptance test.

   ```bash
   python3 solution.py
   python3 test_lab.py
   ```
8. Compare the selected threshold with 0.50 and quantify alerts, missed fraud value, and review workload.
9. Complete evidence/decision_memo.md with the recommendation and two limitations.

## Acceptance criteria

Threshold selection uses validation only; final test metrics are reported once; threshold_analysis.csv reconciles confusion counts; and the memo justifies the operating point from cost and review capacity.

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
