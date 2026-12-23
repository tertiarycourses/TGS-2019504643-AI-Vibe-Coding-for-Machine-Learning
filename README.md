# AI Vibe Coding for Machine Learning

Use an AI coding assistant inside a controlled, test-driven Python workflow to build, compare and question machine-learning models on realistic business data.

| Course detail | Information |
|---|---|
| Course code | `TGS-2019504643` |
| Registered course title | AI Vibe Coding for Machine Learning |
| Programme | WSQ |
| Duration | 2 days, 16 hours (including 2.5 hours of assessment) |
| Registration | [View course details and register](https://www.tertiarycourses.com.sg/wsq-ai-vibe-coding-for-machine-learning-scikit-learn.html) |
| Funding | Up to 50% SkillsFuture course fee funding, or up to 70% for eligible SME employees and Singapore Citizens aged 40 and above. Eligibility and terms apply. |
| Courseware | Version 21.1 |

## About the course

Catch a fraud hiding in 30,000 card payments, watch a circuit-board model memorise its noise, compress 24 turbine sensors into three numbers and teach a taxi to drive with rewards. You run finished Streamlit demos, then solve a new problem with prompts you write yourself. The stack: Python, pandas, NumPy, scikit-learn, Streamlit and Gymnasium.

## Learning outcomes

- LO1: Build reproducible pandas and scikit-learn workflows through an AI-assisted, test-driven coding process.
- LO2: Apply classification algorithms and evaluate probabilities, errors, thresholds, calibration and business trade-offs.
- LO3: Apply regression algorithms and diagnose baselines, residuals, regularisation, uncertainty and segment error.
- LO4: Apply unsupervised learning for clustering, customer segmentation, novelty detection and anomaly investigation.
- LO5: Apply PCA and related dimensionality-reduction methods within leakage-safe model-selection and delivery workflows.

## Topics covered

1. Supervised Learning: linear and logistic regression, KNN, trees, SVM, Random Forest, XGBoost, loss, overfitting, L1/L2 and evaluation
2. Unsupervised Learning: K-Means, the elbow method, hierarchical clustering, neighbours and PCA
3. Anomaly Detection: z-score, Isolation Forest, Local Outlier Factor and One-Class SVM
4. Neural Networks: dense layers, back-propagation and overfitting cures
5. Reinforcement Learning: Bellman equation, Q-learning and PPO in Gymnasium

## Courseware

- [Trainer Slides — v21.1](courseware/AI%20Vibe%20Coding%20for%20Machine%20Learning-v21.1.pptx) (animated concept visuals)
- [Learner Slides — PDF](courseware/AI%20Vibe%20Coding%20for%20Machine%20Learning-v21.1.pdf)
- [Learner Guide — PDF](courseware/LG-AI%20Vibe%20Coding%20for%20Machine%20Learning.pdf) · [Word](courseware/LG-AI%20Vibe%20Coding%20for%20Machine%20Learning.docx)
- [Lesson Plan — PDF](courseware/LP-AI%20Vibe%20Coding%20for%20Machine%20Learning.pdf) · [Word](courseware/LP-AI%20Vibe%20Coding%20for%20Machine%20Learning.docx)

## Hands-on labs

### Demonstration labs (run and compare)

| Lab | Use case | Topic | Time |
|---|---|---:|---:|
| 1A | [Card fraud: compare algorithms and balancing](labs/demo-1a-card-fraud-balancing/) | 1 | 25 min |
| 1B | [Defect detection: overfitting and regularisation](labs/demo-1b-defect-overfitting/) | 1 | 20 min |
| 1C | [Resale flat prices: compare regressions](labs/demo-1c-hdb-price-regression/) | 1 | 15 min |
| 2A | [Customer segmentation: K-Means, elbow, hierarchy, neighbours](labs/demo-2a-customer-segmentation/) | 2 | 25 min |
| 2B | [Wind turbine: compress 24 sensors with PCA](labs/demo-2b-turbine-pca/) | 2 | 20 min |
| 3A | [Find strange card transactions](labs/demo-3a-strange-transactions/) | 3 | 25 min |
| 4A | [Neural network: predict machine failure](labs/demo-4a-machine-failure-neural-net/) | 4 | 30 min |
| 5A | [Taxi dispatch: Q-learning and Bellman](labs/demo-5a-taxi-dispatch-qlearning/) | 5 | 25 min |
| 5B | [CartPole: Q-learning against PPO](labs/demo-5b-cartpole-q-vs-ppo/) | 5 | 20 min |

### Challenge labs (write your own prompts)

| Lab | Use case | Topic | Time |
|---|---|---:|---:|
| 1D | [Which subscribers are about to leave?](labs/challenge-1d-telco-churn/) | 1 | 30 min |
| 2C | [Group 800 stores by what they order](labs/challenge-2c-wholesale-stores/) | 2 | 30 min |
| 3B | [Whose login looks wrong?](labs/challenge-3b-login-anomalies/) | 3 | 25 min |
| 4B | [Which patients will miss their appointment?](labs/challenge-4b-clinic-no-show/) | 4 | 30 min |
| 5C | [Teach an agent when to restock](labs/challenge-5c-inventory-restock/) | 5 | 30 min |

### Assessment practice labs

Labs 1–10 (financial analytics, with starter and solution scripts and automated tests) are listed in [labs/README.md](labs/README.md).

## Run a demonstration lab

```bash
cd labs/demo-1a-card-fraud-balancing
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
python3 -m pip install -r requirements.txt
streamlit run app.py
```

For Labs 1–10 run `python3 solution.py` and `python3 -m pytest -q` instead.

## Data and governance

All supplied records are synthetic and designed for training. Do not paste confidential, personal or regulated data into an unapproved AI service. A generated script is not accepted merely because it runs: learners must retain prompts, code versions, assertions, reconciliation evidence, hold-out metrics, limitations and human-review controls.

## Public distribution boundary

This repository publishes the learner-facing courseware: slides (PPTX and PDF), Learner Guide, Lesson Plan and labs. Candidate assessment papers, answer keys, the Facilitator Guide, the Assessment Plan and source reference material are trainer-only and are intentionally excluded from this public repository.

## Links

- [Course page and registration](https://www.tertiarycourses.com.sg/wsq-ai-vibe-coding-for-machine-learning-scikit-learn.html)
- [Tertiary Infotech Academy](https://www.tertiarycourses.com.sg/)

---

Courseware developed and delivered by **Tertiary Infotech Academy Pte Ltd**.
