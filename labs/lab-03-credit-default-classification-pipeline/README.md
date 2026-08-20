# Lab 3: Credit Default Classification Pipeline

## Goal

Use vibe coding to create a complete scikit-learn pipeline that predicts 90-day credit default from mixed numeric and categorical customer features.

## Alignment

- Objective: LO2 · A3/A5/A6 · K3/K6 — build a leakage-safe binary classification pipeline
- Dataset: `data/credit_default.csv`
- Deliverable: A fitted classification pipeline, metrics JSON, confusion matrix, ROC curve, feature dictionary, and scored hold-out file
- Tools: Python, pandas, scikit-learn, joblib, matplotlib, approved AI coding assistant
- Suggested time: 90 minutes

## Scenario

You are working in a financial analytics team. The data is synthetic and deliberately designed for training. Treat all identifiers as confidential even though they are mock records. Your result must be reproducible and suitable for a second analyst to review.

## Prompt contract

> Write solution.py for binary credit-default prediction from data/credit_default.csv. Treat default_90d as the target. Drop customer_id and any post-outcome fields. Use train_test_split with stratify and random_state=42. Build a ColumnTransformer with median imputation and StandardScaler for numeric columns and most-frequent imputation plus OneHotEncoder(handle_unknown='ignore') for categoricals. Compare LogisticRegression(class_weight='balanced') and RandomForestClassifier(class_weight='balanced'). Evaluate accuracy, precision, recall, F1, ROC-AUC, PR-AUC, and confusion matrix only on the held-out test set. Save the best complete pipeline.

## Step-by-step

1. Activate the environment and inspect target prevalence.

   ```bash
   python3 -m pip install -r requirements.txt
   python3 -c "import pandas as pd; d=pd.read_csv('data/credit_default.csv'); print(d.default_90d.value_counts(normalize=True))"
   ```
2. Identify fields unavailable at application time and document why they must be excluded.
3. Submit the prompt contract and save the first draft as starter.py.
4. Review whether preprocessing is inside the Pipeline and fitted on training data only.
5. Run the draft; capture metrics and any warning or error.

   ```bash
   python3 starter.py
   ```
6. Ask the AI to correct only evidenced issues, then save solution.py.
7. Run the validated solution and acceptance test.

   ```bash
   python3 solution.py
   python3 test_lab.py
   ```
8. Open output/metrics.json and output/confusion_matrix.png; explain the false-negative consequence.
9. Load output/default_pipeline.joblib and score the provided new_applicants.csv.

   ```bash
   python3 score_new.py
   ```

## Acceptance criteria

The pipeline trains without leakage, produces all required metrics and plots, reloads with joblib, scores unseen applicants with valid probabilities, and achieves ROC-AUC at or above the lab baseline.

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
