# Lab 7: Customer Segmentation with K-Means

## Goal

Build a scaled K-Means workflow, compare candidate K values, select a stable solution, and translate cluster labels into useful financial customer profiles.

## Alignment

- Objective: LO4 · A6/A7 · K2/K7 — create, evaluate, and profile customer segments
- Dataset: `data/customer_segmentation.csv`
- Deliverable: K-selection evidence, fitted clustering pipeline, customer segment file, profile table, PCA visualisation, and segment action brief
- Tools: Python, pandas, scikit-learn, matplotlib, seaborn, approved AI coding assistant
- Suggested time: 90 minutes

## Scenario

You are working in a financial analytics team. The data is synthetic and deliberately designed for training. Treat all identifiers as confidential even though they are mock records. Your result must be reproducible and suitable for a second analyst to review.

## Prompt contract

> Create solution.py for customer segmentation using data/customer_segmentation.csv. Exclude customer_id. Standardise numeric features. Evaluate K=2..6 using inertia, silhouette score, and stability across random seeds. Fit the selected K-Means model with n_init='auto' and random_state=42. Save segment assignments, original-unit profile means, cluster sizes, inertia/silhouette plots, and a 2D PCA visualisation used only for display. Do not invent personas until profiles are calculated; label segments from evidence and state that labels are analyst interpretations.

## Step-by-step

1. Install requirements and inspect feature units and missing values.

   ```bash
   python3 -m pip install -r requirements.txt
   python3 -c "import pandas as pd; d=pd.read_csv('data/customer_segmentation.csv'); print(d.describe(include='all').T.to_string())"
   ```
2. Generate starter.py and verify that customer_id is excluded and features are scaled.
3. Run the draft and inspect K-selection charts.

   ```bash
   python3 starter.py
   ```
4. Check whether the selected K is stable across seeds and whether any cluster is too small to act on.
5. Refine evidenced defects and save solution.py.
6. Run the solution and automated test.

   ```bash
   python3 solution.py
   python3 test_lab.py
   ```
7. Read output/segment_profiles.csv in original units and assign evidence-based names in output/segment_actions.md.
8. Verify every source customer has exactly one segment and the cluster-size total matches the dataset.

## Acceptance criteria

Every customer receives one segment; profiles are reported in original units; K=2..6 evidence exists; chosen clusters are non-empty and stable; and the segment action brief separates measured facts from analyst interpretation.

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
