# Lab 9: PCA for Financial Risk Features

## Goal

Standardise a financial customer feature set, fit PCA, select a defensible component count, interpret loadings, and compare segmentation before and after reduction.

## Alignment

- Objective: LO5 · A8/A9/A10 · K5/K6 — reduce dimensions, interpret loadings, and test downstream clustering
- Dataset: `data/financial_features.csv`
- Deliverable: Scree and cumulative-variance charts, loading table, PCA scores, before/after clustering comparison, and interpretation note
- Tools: Python, pandas, scikit-learn PCA and KMeans, matplotlib, seaborn, approved AI coding assistant
- Suggested time: 90 minutes

## Scenario

You are working in a financial analytics team. The data is synthetic and deliberately designed for training. Treat all identifiers as confidential even though they are mock records. Your result must be reproducible and suitable for a second analyst to review.

## Prompt contract

> Create solution.py for PCA on data/financial_features.csv. Exclude customer_id. Standardise every numeric input within a Pipeline, fit PCA with all components, save individual and cumulative explained variance, choose the smallest component count reaching at least 85% cumulative variance, refit with that count, and save component scores and loadings. For each component report the top three features by absolute loading with signs. Compare K-Means silhouette and stability on the standardised full features versus selected PCA scores. Create a scree chart, cumulative chart, loading heatmap, and PC1/PC2 segment plot. Do not claim components are causal.

## Step-by-step

1. Install requirements and inspect feature units and correlations.

   ```bash
   python3 -m pip install -r requirements.txt
   python3 -c "import pandas as pd; d=pd.read_csv('data/financial_features.csv'); print(d.drop(columns='customer_id').describe().T.to_string()); print(d.drop(columns='customer_id').corr().round(2).to_string())"
   ```
2. Generate starter.py and verify scaling occurs before PCA.
3. Run the draft and inspect the variance table and chosen component count.

   ```bash
   python3 starter.py
   ```
4. Check loading orientation, feature names, and whether absolute values are used only for ranking.
5. Refine any evidenced issue and save solution.py.
6. Run the solution and automated tests.

   ```bash
   python3 solution.py
   python3 test_lab.py
   ```
7. Compare silhouette and stability before/after PCA; do not assume PCA must improve clustering.
8. Write evidence/pca_interpretation.md with component labels, evidence, and limitations.

## Acceptance criteria

Selected components reach at least 85% cumulative variance, all loadings map to the correct feature names, PCA scores are finite, comparison metrics exist, and interpretation distinguishes mathematical association from causation.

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
