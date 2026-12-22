# Challenge 1D: Which subscribers are about to leave?

Topic 1 · about 30 minutes · **you write the prompts**

A mobile operator loses 16% of subscribers a year. The retention team can phone 200 of the 1,400 customers in data/churn_to_score.csv this month.

## Your goal

Rank the 1,400 customers by churn risk and hand the team 200 names.

## Raw data

- [`data/churn_train.csv`](data/churn_train.csv): 5,600 past customers with churned (0/1). Some data_gb and monthly_fee_sgd values are blank.
- [`data/churn_to_score.csv`](data/churn_to_score.csv): 1,400 current customers, no answer column.

## Deliver

predictions.csv with columns customer_id, churn_probability (one row per customer in churn_to_score.csv).

- [ ] A train/validation split of your own, with preprocessing fitted on train only
- [ ] At least three algorithms compared, one of them a plain baseline
- [ ] Precision and recall for the top 200, not accuracy
- [ ] One paragraph: which mistake is more expensive here, and what threshold that implies

## Write your own prompt

There is no prompt to copy here. Write yours in `MY_PROMPTS.md`, covering these six things in your own words:

| Part | Answer this |
|---|---|
| Business question | What decision will someone make with the output? |
| Data | Which file, which columns, what is one row, what is missing or odd? |
| Method | Which problem type is it, and which algorithms should be compared? |
| Rules | What must never happen (leakage, using the answer column, dropping rows silently)? |
| Evidence | Which metrics and charts would convince you it is right? |
| Output | Which files, with which columns? |

Send it, run the code, then improve the prompt from what you observe. Keep every version: your prompt history is part of your evidence.

## Check your work

```bash
cd labs/challenge-1d-telco-churn
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py          # the app your prompt produced
```

```bash
python3 check.py
```

All data is synthetic and built for training.
