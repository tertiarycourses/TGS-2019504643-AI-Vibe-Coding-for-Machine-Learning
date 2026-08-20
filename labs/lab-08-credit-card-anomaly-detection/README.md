# Lab 8: Credit Card Anomaly Detection

## Goal

Use IsolationForest to rank unusual transactions, compare it with simple business rules, and audit false positives without calling every anomaly fraud.

## Alignment

- Objective: LO4 · A7/A8 · K2/K7 — detect, diagnose, and improve anomaly-review results
- Dataset: `data/card_anomalies.csv`
- Deliverable: Ranked anomaly queue, reason codes, overlap analysis, top-case report, charts, and a human-review checklist
- Tools: Python, pandas, scikit-learn IsolationForest, matplotlib, approved AI coding assistant
- Suggested time: 80 minutes

## Scenario

You are working in a financial analytics team. The data is synthetic and deliberately designed for training. Treat all identifiers as confidential even though they are mock records. Your result must be reproducible and suitable for a second analyst to review.

## Prompt contract

> Create solution.py for anomaly investigation on data/card_anomalies.csv. Exclude transaction_id, customer_id, and confirmed_fraud from model inputs. Encode categorical merchant_channel safely, scale numeric features, and fit IsolationForest(random_state=42). Treat contamination as a scenario parameter, not known truth. Create anomaly_score where higher means more unusual, rank every record, add transparent reason codes for unusually high amount, distance, velocity, night use, and new device, and compare the top 3% with the withheld confirmed_fraud field only as retrospective evaluation. Save queue and evidence plots; never label anomalies as proven fraud.

## Step-by-step

1. Install requirements and inspect rare-event prevalence without using it as a model feature.

   ```bash
   python3 -m pip install -r requirements.txt
   python3 -c "import pandas as pd; d=pd.read_csv('data/card_anomalies.csv'); print(d.confirmed_fraud.mean()); print(d.describe(include='all').T.to_string())"
   ```
2. Generate starter.py and verify identifiers and confirmed_fraud are excluded from X.
3. Run the draft and inspect score direction and the top-ranked records.

   ```bash
   python3 starter.py
   ```
4. Check reason codes against raw fields and compare top 1%, 3%, and 5% review queues.
5. Refine the prompt if score direction, encoding, or language is incorrect; save solution.py.
6. Run the corrected solution and automated test.

   ```bash
   python3 solution.py
   python3 test_lab.py
   ```
7. Review output/anomaly_queue.csv and write evidence/top_case_review.md for five cases.
8. Complete evidence/human_review_checklist.md with escalation, privacy, and false-positive controls.

## Acceptance criteria

All records receive finite scores and ranks, higher scores correspond to greater unusualness, reason codes reconcile to features, prohibited fields are excluded from training, and outputs consistently use 'anomaly' rather than asserting fraud.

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
