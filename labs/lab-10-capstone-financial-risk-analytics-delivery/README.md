# Lab 10: Capstone — Financial Risk Analytics Delivery

## Goal

Complete a realistic lender analytics brief by combining pandas quality checks, credit-default classification, loss regression, customer segmentation, anomaly ranking, and PCA evidence into one reproducible delivery.

## Alignment

- Objective: LO1–LO5 · A1–A10 · K1–K7 — deliver a reproducible, governed end-to-end analytics workflow
- Dataset: `data/portfolio_capstone.csv`
- Deliverable: A command-line analytics pipeline, validated outputs, charts, model artifacts, executive summary, prompt log, model cards, and audit manifest
- Tools: Python, pandas, scikit-learn, joblib, matplotlib, JSON, approved AI coding assistant
- Suggested time: 120 minutes

## Scenario

You are working in a financial analytics team. The data is synthetic and deliberately designed for training. Treat all identifiers as confidential even though they are mock records. Your result must be reproducible and suitable for a second analyst to review.

## Prompt contract

> You are a senior analytics engineer supporting a Singapore lender. Build a modular project that reads data/portfolio_capstone.csv and creates: (1) a data-quality report, (2) a default-risk classification pipeline and threshold decision, (3) an expected-loss regression model, (4) customer segments, (5) an IsolationForest anomaly review queue, and (6) a PCA explained-variance and loading report. Use leakage-safe splits and preprocessing Pipelines, fixed random states, business-readable metrics, explicit assertions, and no external data. Write outputs to output/, models to models/, charts to output/charts/, and a JSON manifest containing file hashes, row counts, prompt version, package versions, and run time. Never expose customer identifiers in charts or summaries and never call an anomaly proven fraud.

## Step-by-step

1. Read scenario.md and acceptance.md before inspecting code; list deliverables and forbidden actions.
2. Create and activate the environment, then install dependencies.

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python3 -m pip install -r requirements.txt
   ```
3. Run the baseline project tests to see the deliberate failures before asking the AI to change anything.

   ```bash
   python3 -m pytest -q
   ```
4. Break the capstone into small prompt contracts: data audit, classification, regression, segmentation, anomaly detection, PCA, and manifest.
5. Save every prompt and response summary in evidence/prompt_log.md; apply one change at a time.
6. Run main.py after each change and keep the exact error or failed assertion as evidence.

   ```bash
   python3 main.py
   ```
7. Run the full acceptance suite and resolve every failure without weakening a test.

   ```bash
   python3 -m pytest -q
   ```
8. Inspect output/manifest.json and verify hashes, row counts, package versions, and file inventory.

   ```bash
   python3 verify_manifest.py
   ```
9. Complete output/executive_summary.md with four decisions, quantified evidence, limitations, and human-review controls.
10. Present a five-minute walkthrough showing the prompt contract, one failed test, the corrected code, and the final evidence.

## Acceptance criteria

All pytest checks pass; manifest verification passes; outputs reconcile to source row counts; no leakage or identifiers appear in charts; every model has a card; the executive summary cites metrics and limitations; and the run is reproducible from a clean environment.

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
