# Source and Coverage Record — v20.0

Course: **AI Vibe Coding for Data Analytics**
Course code: **TGS-2019504643**
Release date: **20 August 2026**

## Source basis

- Approved course proposal, assessment plan and competency-mapping files in `course_application/`.
- Legacy trainer deck: `courseware/reference/WSQ - Master Trainer Slides - Basic Machine Learning with Scikit-Learn Course - v18.pptx`.
- Current scikit-learn official User Guide and its supervised learning, unsupervised learning, decomposition, outlier detection, model selection and Pipeline/composition sections.
- Course-owned synthetic finance datasets and runnable Python labs; no external personal or regulated data is included.

## Scikit-learn coverage

| Capability | Deck coverage | Applied evidence |
|---|---:|---|
| Shared estimator workflow, pandas, preprocessing, ColumnTransformer, Pipeline and validation | 19–41 | Labs 1–2 |
| Classification, imbalance, confusion-matrix economics, ranking, calibration, thresholds and multiclass inspection | 43–65 | Labs 3–4 |
| Regression families, baselines, metrics, residuals, regularisation, tuning and uncertainty | 66–90 | Labs 5–6 |
| Unsupervised learning, cluster families, geometry, validation, novelty/outlier modes and anomaly algorithms | 92–114 | Labs 7–8 |
| Dimensionality reduction, PCA mechanics, alternative methods, validation and delivery | 115–136 | Labs 9–10 |

## Coverage decisions

- The course teaches model-family selection from the decision and data structure rather than presenting one algorithm as universally best.
- Finance examples include credit default classification, fraud-review thresholds, loan-loss regression, customer segmentation, credit-card anomaly review and financial-risk PCA.
- Anomaly scores are consistently framed as review priorities, not proof of fraud.
- All preprocessing and dimensionality reduction are taught inside validation-safe Pipelines.
- Slides remain concept-led; detailed prompts, commands, acceptance criteria and troubleshooting are in the Learner Guide and individual lab folders.
