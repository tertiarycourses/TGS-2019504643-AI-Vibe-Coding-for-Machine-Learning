# AI Vibe Coding for Data Analytics — Learner Guide

**Course code:** TGS-2019504643
**Version:** v19.0 · 20 August 2026

## Learning outcomes

- LO1: Understand and apply machine learning concepts through an AI-assisted, test-driven coding workflow.
- LO2: Understand and apply classification methods and evaluate business trade-offs.
- LO3: Understand and apply regression methods for financial prediction.
- LO4: Understand and apply clustering methods for segmentation and anomaly investigation.
- LO5: Understand and apply PCA methods for dimensionality reduction and model diagnosis.

## Environment setup

```bash
python3 --version
python3 -m pip --version
git --version
```

Use synthetic or approved data only. Work from the individual lab folder, retain the first AI draft, run the supplied tests, and record every evidence-led refinement.

## Topic 01 — AI Vibe Coding and Machine Learning Fundamentals

Prompt contracts · pandas · supervised vs unsupervised learning · validation · privacy

### Key concepts

- **Vibe coding is a controlled loop:** Specify the analytical question, generate code, run it, inspect evidence, refine the prompt, and retain an audit trail.
- **A prompt is a testable contract:** State role, business context, dataset schema, required outputs, constraints, checks, and exact file names.
- **pandas is the data workbench:** Use DataFrames to import, profile, clean, transform, aggregate, join, and validate business data.
- **Problem type comes first:** Classification predicts a class, regression predicts a number, clustering groups without labels, and anomaly detection ranks unusual cases.
- **Evidence beats plausible code:** Successful execution, schema assertions, hold-out metrics, and reconciled totals are stronger than an AI explanation.
- **Protect sensitive data:** Use synthetic or de-identified records, minimise fields, avoid secrets in prompts, and document assumptions.

### Lab 1 — Prompt-to-Pandas Transaction Audit

**Alignment:** LO1 · A1/A2 · K1/K4 — specify, generate, test, and refine a pandas data-quality workflow
**Suggested duration:** 70 minutes
**Dataset:** `data/transactions_dirty.csv`

Use a prompt contract to generate and validate a pandas script that profiles a synthetic credit-card transaction file, repairs data types, flags defects, and produces an auditable summary.

#### Prompt contract

> Act as a senior financial data analyst. Create a Python script named solution.py that reads data/transactions_dirty.csv with pandas; parses transaction_time; normalises merchant_category; coerces amount_sgd to numeric; removes duplicate transaction_id values; flags missing customer_id, non-positive amounts, and future timestamps; writes output/transactions_clean.csv and output/quality_report.json. Add schema assertions, print before/after row counts, and do not invent replacement values for missing identifiers.

#### Detailed procedure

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

#### Acceptance criteria

test_lab.py passes; the cleaned output contains unique transaction IDs, parsed dates, numeric positive amounts, no future timestamps, and a quality report whose row counts reconcile exactly.

#### Evidence to retain

- Initial and final prompts, with evidence-led refinements.
- Exact errors, failed assertions and final automated-test output.
- Required tables, metrics, charts and model artifacts.
- One limitation and one human-review control.

### Lab 2 — Financial EDA and Feature Engineering

**Alignment:** LO1 · A1/A2 · K1/K4 — use pandas to turn raw transactions into decision-ready features
**Suggested duration:** 70 minutes
**Dataset:** `data/transactions_clean.csv`

Generate a feature-engineering workflow that aggregates transaction behaviour by customer, visualises spending patterns, and protects against divide-by-zero and leakage.

#### Prompt contract

> Create solution.py for a Singapore card portfolio. Read data/transactions_clean.csv. Produce one row per customer with transaction_count, total_spend_sgd, average_ticket_sgd, weekend_share, international_share, decline_rate, night_txn_share, category_diversity, and days_active. Save output/customer_features.csv and output/eda_summary.csv. Create four labelled PNG charts. Add assertions for grain, finite values, and total-spend reconciliation. Explain every business assumption in comments and never use the target fraud_flag as an input feature.

#### Detailed procedure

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

#### Acceptance criteria

The customer feature table has one unique row per customer, no target leakage, no NaN/inf values, total spend reconciles to source within one cent, and all four charts are created.

#### Evidence to retain

- Initial and final prompts, with evidence-led refinements.
- Exact errors, failed assertions and final automated-test output.
- Required tables, metrics, charts and model artifacts.
- One limitation and one human-review control.

## Topic 02 — Classification and Performance Evaluation

Credit default and fraud risk · pipelines · confusion matrix · thresholds · ROC-AUC

### Key concepts

- **Classification predicts categories:** A binary classifier estimates the probability of an event such as default, churn, or fraud.
- **Preprocessing belongs in a Pipeline:** Impute, scale, encode, and fit together so training and scoring apply the same transformations.
- **Split before learning:** Fit every learned transformation on training data only to prevent leakage from the test set.
- **Accuracy can hide failure:** For rare financial events, precision, recall, F1, PR-AUC, and the confusion matrix reveal operational trade-offs.
- **Thresholds encode policy:** A lower threshold catches more risky cases but sends more legitimate cases for review.
- **Probability needs calibration:** A score of 0.70 should mean roughly seven events in ten among cases scored near 0.70.

### Lab 3 — Credit Default Classification Pipeline

**Alignment:** LO2 · A3/A5/A6 · K3/K6 — build a leakage-safe binary classification pipeline
**Suggested duration:** 90 minutes
**Dataset:** `data/credit_default.csv`

Use vibe coding to create a complete scikit-learn pipeline that predicts 90-day credit default from mixed numeric and categorical customer features.

#### Prompt contract

> Write solution.py for binary credit-default prediction from data/credit_default.csv. Treat default_90d as the target. Drop customer_id and any post-outcome fields. Use train_test_split with stratify and random_state=42. Build a ColumnTransformer with median imputation and StandardScaler for numeric columns and most-frequent imputation plus OneHotEncoder(handle_unknown='ignore') for categoricals. Compare LogisticRegression(class_weight='balanced') and RandomForestClassifier(class_weight='balanced'). Evaluate accuracy, precision, recall, F1, ROC-AUC, PR-AUC, and confusion matrix only on the held-out test set. Save the best complete pipeline.

#### Detailed procedure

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


#### Acceptance criteria

The pipeline trains without leakage, produces all required metrics and plots, reloads with joblib, scores unseen applicants with valid probabilities, and achieves ROC-AUC at or above the lab baseline.

#### Evidence to retain

- Initial and final prompts, with evidence-led refinements.
- Exact errors, failed assertions and final automated-test output.
- Required tables, metrics, charts and model artifacts.
- One limitation and one human-review control.

### Lab 4 — Fraud Threshold and Cost-Sensitive Review

**Alignment:** LO2 · A4/A5/A6 · K3/K6 — select and justify a classification threshold using business cost
**Suggested duration:** 80 minutes
**Dataset:** `data/card_fraud.csv`

Refine a fraud-risk classifier by testing probability thresholds, plotting precision-recall and ROC curves, and translating false positives/negatives into indicative monetary cost.

#### Prompt contract

> Create solution.py that trains a leakage-safe fraud classifier on data/card_fraud.csv, then evaluates thresholds from 0.05 to 0.95. For each threshold calculate TP, FP, TN, FN, precision, recall, F1, alerts, and indicative cost where each false negative costs the transaction amount and each false positive costs SGD 8 of review effort. Do not tune on the test set: choose the threshold on a validation split, then report final metrics on an untouched test split. Save threshold_analysis.csv, final_metrics.json, PR/ROC/cost plots, and scored_test.csv.

#### Detailed procedure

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

#### Acceptance criteria

Threshold selection uses validation only; final test metrics are reported once; threshold_analysis.csv reconciles confusion counts; and the memo justifies the operating point from cost and review capacity.

#### Evidence to retain

- Initial and final prompts, with evidence-led refinements.
- Exact errors, failed assertions and final automated-test output.
- Required tables, metrics, charts and model artifacts.
- One limitation and one human-review control.

## Topic 03 — Regression and Predictive Modelling

Expected loss · linear models · residuals · MAE/RMSE/R2 · regularisation

### Key concepts

- **Regression predicts a number:** Financial examples include expected loss, recovery amount, monthly spend, and property value.
- **A baseline sets the bar:** Compare the model with a simple mean or median predictor before celebrating improvement.
- **Residuals reveal structure:** Plot prediction errors against predictions and key features to find bias, drift, or missing nonlinear relationships.
- **Metrics answer different questions:** MAE is directly interpretable, RMSE penalises large misses, and R2 measures explained variation.
- **Regularisation controls variance:** Ridge shrinks coefficients; Lasso can set weak coefficients to zero; Elastic Net combines both.
- **Intervals support decisions:** A point forecast without uncertainty may encourage overconfident lending or provisioning.

### Lab 5 — Loan Loss Regression

**Alignment:** LO3 · A1/A2 · K2/K3 — select, train, and evaluate regression models for expected loss
**Suggested duration:** 90 minutes
**Dataset:** `data/loan_losses.csv`

Generate a regression workflow that predicts expected loan loss in SGD and compares transparent and nonlinear models against a baseline.

#### Prompt contract

> Build solution.py to predict expected_loss_sgd from data/loan_losses.csv. Exclude loan_id and post_outcome_recovery_sgd. Use train_test_split(random_state=42), a ColumnTransformer, and Pipelines. Compare DummyRegressor(strategy='median'), LinearRegression, RidgeCV, and RandomForestRegressor. Report MAE, RMSE, and R2 on held-out data. Produce actual-vs-predicted and residual plots plus MAE by product_type. Select the model using hold-out MAE but discuss explainability and segment error. Save the complete pipeline and model_card.md.

#### Detailed procedure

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

#### Acceptance criteria

The selected model beats the median baseline MAE, leakage fields are excluded, required plots and segment errors exist, predictions are finite and non-negative after business-rule handling, and the pipeline reloads successfully.

#### Evidence to retain

- Initial and final prompts, with evidence-led refinements.
- Exact errors, failed assertions and final automated-test output.
- Required tables, metrics, charts and model artifacts.
- One limitation and one human-review control.

### Lab 6 — Regression Diagnostics and Regularisation

**Alignment:** LO3 · A3/A4 · K2/K3 — diagnose bias, variance, multicollinearity, and unstable coefficients
**Suggested duration:** 75 minutes
**Dataset:** `data/monthly_spend.csv`

Use Ridge, Lasso, and Elastic Net with cross-validation to stabilise a financial-spend model and interpret residual evidence rather than relying on one score.

#### Prompt contract

> Create solution.py to predict next_month_spend_sgd from data/monthly_spend.csv. Use Pipeline(StandardScaler, model) and compare LinearRegression, RidgeCV, LassoCV, and ElasticNetCV with 5-fold cross-validation on the training set. Keep the test set untouched until the final comparison. Save CV metrics, hold-out MAE/RMSE/R2, coefficient table, coefficient plot, residual-vs-predicted plot, and residual histogram. Add assertions that preprocessing is inside each pipeline and all outputs are finite.

#### Detailed procedure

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

#### Acceptance criteria

Scaling occurs within each pipeline, cross-validation never touches the test set, all four models are compared, diagnostic plots exist, and the recommendation cites both performance and coefficient stability.

#### Evidence to retain

- Initial and final prompts, with evidence-led refinements.
- Exact errors, failed assertions and final automated-test output.
- Required tables, metrics, charts and model artifacts.
- One limitation and one human-review control.

## Topic 04 — Clustering, Segmentation and Anomaly Detection

K-Means · hierarchical clustering · silhouette · IsolationForest · diagnosis

### Key concepts

- **Clustering learns groups without labels:** Customer segments emerge from patterns in behaviour rather than a pre-existing target column.
- **Scale changes distance:** Standardise monetary and count features before distance-based methods or the largest unit dominates.
- **K-Means assumes compact groups:** It works best for roughly spherical, similarly sized clusters and is sensitive to outliers and initialisation.
- **Silhouette is diagnostic evidence:** The score combines cohesion and separation, but business usefulness and stability still decide the final K.
- **Anomaly detection ranks unusual cases:** IsolationForest isolates rare patterns efficiently; the score is a review priority, not proof of fraud.
- **Segments require profiling:** Name clusters only after comparing feature means, sizes, value, risk, and plausible actions.

### Lab 7 — Customer Segmentation with K-Means

**Alignment:** LO4 · A6/A7 · K2/K7 — create, evaluate, and profile customer segments
**Suggested duration:** 90 minutes
**Dataset:** `data/customer_segmentation.csv`

Build a scaled K-Means workflow, compare candidate K values, select a stable solution, and translate cluster labels into useful financial customer profiles.

#### Prompt contract

> Create solution.py for customer segmentation using data/customer_segmentation.csv. Exclude customer_id. Standardise numeric features. Evaluate K=2..6 using inertia, silhouette score, and stability across random seeds. Fit the selected K-Means model with n_init='auto' and random_state=42. Save segment assignments, original-unit profile means, cluster sizes, inertia/silhouette plots, and a 2D PCA visualisation used only for display. Do not invent personas until profiles are calculated; label segments from evidence and state that labels are analyst interpretations.

#### Detailed procedure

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

#### Acceptance criteria

Every customer receives one segment; profiles are reported in original units; K=2..6 evidence exists; chosen clusters are non-empty and stable; and the segment action brief separates measured facts from analyst interpretation.

#### Evidence to retain

- Initial and final prompts, with evidence-led refinements.
- Exact errors, failed assertions and final automated-test output.
- Required tables, metrics, charts and model artifacts.
- One limitation and one human-review control.

### Lab 8 — Credit Card Anomaly Detection

**Alignment:** LO4 · A7/A8 · K2/K7 — detect, diagnose, and improve anomaly-review results
**Suggested duration:** 80 minutes
**Dataset:** `data/card_anomalies.csv`

Use IsolationForest to rank unusual transactions, compare it with simple business rules, and audit false positives without calling every anomaly fraud.

#### Prompt contract

> Create solution.py for anomaly investigation on data/card_anomalies.csv. Exclude transaction_id, customer_id, and confirmed_fraud from model inputs. Encode categorical merchant_channel safely, scale numeric features, and fit IsolationForest(random_state=42). Treat contamination as a scenario parameter, not known truth. Create anomaly_score where higher means more unusual, rank every record, add transparent reason codes for unusually high amount, distance, velocity, night use, and new device, and compare the top 3% with the withheld confirmed_fraud field only as retrospective evaluation. Save queue and evidence plots; never label anomalies as proven fraud.

#### Detailed procedure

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

#### Acceptance criteria

All records receive finite scores and ranks, higher scores correspond to greater unusualness, reason codes reconcile to features, prohibited fields are excluded from training, and outputs consistently use 'anomaly' rather than asserting fraud.

#### Evidence to retain

- Initial and final prompts, with evidence-led refinements.
- Exact errors, failed assertions and final automated-test output.
- Required tables, metrics, charts and model artifacts.
- One limitation and one human-review control.

## Topic 05 — PCA, Validation and Responsible Delivery

Standardisation · explained variance · leakage · cross-validation · model cards

### Key concepts

- **PCA rotates the feature space:** Principal components are orthogonal directions that capture decreasing amounts of variance.
- **Standardise first:** Without scaling, features with large units dominate the components regardless of analytical importance.
- **Explained variance guides dimension:** Cumulative variance helps choose enough components to retain useful structure without keeping every feature.
- **Components need interpretation:** Loadings show which original variables contribute to each component and support defensible business labels.
- **Validation must match deployment:** Use stratified, grouped, or time-based splits that reflect how future data will arrive.
- **Delivery includes governance:** Document data lineage, prompt, code version, metrics, limitations, monitoring, and human review.

### Lab 9 — PCA for Financial Risk Features

**Alignment:** LO5 · A8/A9/A10 · K5/K6 — reduce dimensions, interpret loadings, and test downstream clustering
**Suggested duration:** 90 minutes
**Dataset:** `data/financial_features.csv`

Standardise a financial customer feature set, fit PCA, select a defensible component count, interpret loadings, and compare segmentation before and after reduction.

#### Prompt contract

> Create solution.py for PCA on data/financial_features.csv. Exclude customer_id. Standardise every numeric input within a Pipeline, fit PCA with all components, save individual and cumulative explained variance, choose the smallest component count reaching at least 85% cumulative variance, refit with that count, and save component scores and loadings. For each component report the top three features by absolute loading with signs. Compare K-Means silhouette and stability on the standardised full features versus selected PCA scores. Create a scree chart, cumulative chart, loading heatmap, and PC1/PC2 segment plot. Do not claim components are causal.

#### Detailed procedure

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

#### Acceptance criteria

Selected components reach at least 85% cumulative variance, all loadings map to the correct feature names, PCA scores are finite, comparison metrics exist, and interpretation distinguishes mathematical association from causation.

#### Evidence to retain

- Initial and final prompts, with evidence-led refinements.
- Exact errors, failed assertions and final automated-test output.
- Required tables, metrics, charts and model artifacts.
- One limitation and one human-review control.

### Lab 10 — Capstone — Financial Risk Analytics Delivery

**Alignment:** LO1–LO5 · A1–A10 · K1–K7 — deliver a reproducible, governed end-to-end analytics workflow
**Suggested duration:** 120 minutes
**Dataset:** `data/portfolio_capstone.csv`

Complete a realistic lender analytics brief by combining pandas quality checks, credit-default classification, loss regression, customer segmentation, anomaly ranking, and PCA evidence into one reproducible delivery.

#### Prompt contract

> You are a senior analytics engineer supporting a Singapore lender. Build a modular project that reads data/portfolio_capstone.csv and creates: (1) a data-quality report, (2) a default-risk classification pipeline and threshold decision, (3) an expected-loss regression model, (4) customer segments, (5) an IsolationForest anomaly review queue, and (6) a PCA explained-variance and loading report. Use leakage-safe splits and preprocessing Pipelines, fixed random states, business-readable metrics, explicit assertions, and no external data. Write outputs to output/, models to models/, charts to output/charts/, and a JSON manifest containing file hashes, row counts, prompt version, package versions, and run time. Never expose customer identifiers in charts or summaries and never call an anomaly proven fraud.

#### Detailed procedure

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

#### Acceptance criteria

All pytest checks pass; manifest verification passes; outputs reconcile to source row counts; no leakage or identifiers appear in charts; every model has a card; the executive summary cites metrics and limitations; and the run is reproducible from a clean environment.

#### Evidence to retain

- Initial and final prompts, with evidence-led refinements.
- Exact errors, failed assertions and final automated-test output.
- Required tables, metrics, charts and model artifacts.
- One limitation and one human-review control.

## Assessment preparation

- Written Assessment (SAQ) — 6 open-ended questions, 50 minutes, open book.
- Case Study Assessment — 10 coding tasks, 80 minutes, open book.
- Oral Questioning — 2 questions, 20 minutes, assessor-led (retained from the approved assessment plan; no dedicated LMS link field).

## Glossary

- **Prompt contract:** A natural-language specification with context, schema, outputs, constraints, tests, and evidence requirements.
- **DataFrame:** pandas' two-dimensional labelled table.
- **Pipeline:** A scikit-learn chain that applies preprocessing and modelling consistently.
- **Leakage:** Information unavailable at prediction time that improperly enters model training.
- **Confusion matrix:** Counts of true/false positives and negatives for a classifier.
- **Residual:** Actual value minus predicted value in regression.
- **Silhouette score:** A measure of cluster cohesion and separation ranging from -1 to 1.
- **Anomaly score:** A ranking of how unusual a record appears; not proof of wrongdoing.
- **PCA loading:** The contribution of an original feature to a principal component.
- **Model card:** A concise record of intended use, data, metrics, limitations, and monitoring.
