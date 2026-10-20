# AI Vibe Coding for Data Analytics

Use an AI coding assistant inside a controlled, test-driven Python workflow to build, evaluate and deliver pandas and scikit-learn machine-learning solutions on realistic financial data.

| Course detail | Information |
|---|---|
| Course code | `TGS-2019504643` |
| Registered course title | AI Vibe Coding for Machine Learning |
| Programme | WSQ |
| Duration | 2 days, 16 hours (including 2 hours of assessment) |
| Registration | [View course details and register](https://www.tertiarycourses.com.sg/wsq-ai-vibe-coding-for-machine-learning-scikit-learn.html) |
| Funding | Up to 50% SkillsFuture course fee funding, or up to 70% for eligible SME employees and Singapore Citizens aged 40 and above. Eligibility and terms apply. |
| Courseware | Version 20.0 |

## About the course

This course teaches learners to use an AI coding assistant as part of a controlled analytics workflow: specify a prompt contract, generate Python, review it, run it against realistic synthetic financial data, verify the result with tests and metrics, and refine from evidence. The technical stack is Python, pandas and scikit-learn.

## Learning outcomes

- LO1: Build reproducible pandas and scikit-learn workflows through an AI-assisted, test-driven coding process.
- LO2: Apply classification algorithms and evaluate probabilities, errors, thresholds, calibration and business trade-offs.
- LO3: Apply regression algorithms and diagnose baselines, residuals, regularisation, uncertainty and segment error.
- LO4: Apply unsupervised learning for clustering, customer segmentation, novelty detection and anomaly investigation.
- LO5: Apply PCA and related dimensionality-reduction methods within leakage-safe model-selection and delivery workflows.

## Topics covered

1. AI Vibe Coding and Machine Learning Fundamentals
2. Classification and Performance Evaluation
3. Regression and Predictive Modelling
4. Clustering, Segmentation and Anomaly Detection
5. PCA, Validation and Responsible Delivery

## Courseware

- [Trainer Slides — v20.0](courseware/AI%20Vibe%20Coding%20for%20Data%20Analytics-v20.0.pptx)
- [Learner Slides — PDF](courseware/AI%20Vibe%20Coding%20for%20Data%20Analytics-v20.0.pdf)
- [Learner Guide](courseware/LG-AI%20Vibe%20Coding%20for%20Data%20Analytics.pdf)
- [Lesson Plan](courseware/LP-AI%20Vibe%20Coding%20for%20Data%20Analytics.pdf)

The PowerPoint is concept-led and visual. Detailed procedures are in the Learner Guide and individual lab folders.

The v20 deck contains 146 authored slides with no default PowerPoint placeholders. Its scikit-learn coverage includes the common estimator and Pipeline workflow, classification, regression, unsupervised clustering, dimensionality reduction with PCA, anomaly/novelty detection, model selection, diagnostics and responsible delivery.

## Hands-on labs

| Lab | Financial analytics use case |
|---:|---|
| 1 | [Prompt-to-pandas transaction audit](labs/lab-01-prompt-to-pandas-transaction-audit/) |
| 2 | [Financial EDA and feature engineering](labs/lab-02-financial-eda-and-feature-engineering/) |
| 3 | [Credit-default classification Pipeline](labs/lab-03-credit-default-classification-pipeline/) |
| 4 | [Fraud threshold and cost-sensitive review](labs/lab-04-fraud-threshold-and-cost-sensitive-review/) |
| 5 | [Loan-loss regression](labs/lab-05-loan-loss-regression/) |
| 6 | [Regression diagnostics and regularisation](labs/lab-06-regression-diagnostics-and-regularisation/) |
| 7 | [Customer segmentation with K-Means](labs/lab-07-customer-segmentation-with-k-means/) |
| 8 | [Credit-card anomaly detection](labs/lab-08-credit-card-anomaly-detection/) |
| 9 | [PCA for financial risk features](labs/lab-09-pca-for-financial-risk-features/) |
| 10 | [Governed financial-risk analytics capstone](labs/lab-10-capstone-financial-risk-analytics-delivery/) |

Each folder contains its own README/PDF, realistic synthetic dataset, `requirements.txt`, starter and solution scripts, evidence template and automated test. Several labs also include a scoring script and saved example outputs.

## Run a lab

```bash
cd labs/lab-01-prompt-to-pandas-transaction-audit
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 solution.py
python3 -m pytest -q
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

## Data and governance

All supplied records are synthetic and designed for training. Do not paste confidential, personal or regulated data into an unapproved AI service. A generated script is not accepted merely because it runs: learners must retain prompts, code versions, assertions, reconciliation evidence, hold-out metrics, limitations and human-review controls.

## Public distribution boundary

This repository publishes the learner-facing courseware: slides (PPTX and PDF), Learner Guide, Lesson Plan and labs. Candidate assessment papers, answer keys, the Facilitator Guide, the Assessment Plan and source reference material are trainer-only and are intentionally excluded from this public repository.

## Links

- [Course page and registration](https://www.tertiarycourses.com.sg/wsq-ai-vibe-coding-for-machine-learning-scikit-learn.html)
- [Tertiary Infotech Academy](https://www.tertiarycourses.com.sg/)

---

Courseware developed and delivered by **Tertiary Infotech Academy Pte Ltd**.
