# AI Vibe Coding for Data Analytics

WSQ courseware for **TGS-2019504643**, developed for Tertiary Infotech Academy Pte Ltd.

This course teaches learners to use an AI coding assistant as part of a controlled analytics workflow: specify a prompt contract, generate Python, review it, run it against realistic synthetic financial data, verify the result with tests and metrics, and refine from evidence. The technical stack is Python, pandas and scikit-learn.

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
| 1 | Prompt-to-pandas transaction audit |
| 2 | Financial EDA and feature engineering |
| 3 | Credit-default classification Pipeline |
| 4 | Fraud threshold and cost-sensitive review |
| 5 | Loan-loss regression |
| 6 | Regression diagnostics and regularisation |
| 7 | Customer segmentation with K-Means |
| 8 | Credit-card anomaly detection |
| 9 | PCA for financial risk features |
| 10 | Governed financial-risk analytics capstone |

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

Candidate assessment papers and answer keys are intentionally excluded from this public repository.

## Links

- [Course page](https://www.tertiarycourses.com.sg/wsq-ai-vibe-coding-for-data-analytics.html)
- [Tertiary Infotech Academy](https://www.tertiarycourses.com.sg/)
