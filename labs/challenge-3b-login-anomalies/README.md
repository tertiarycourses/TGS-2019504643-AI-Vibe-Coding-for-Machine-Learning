# Challenge 3B: Whose login looks wrong?

Topic 3 · about 25 minutes · **you write the prompts**

A company logs 9,000 sign-ins. Security can review 100 a week. Stolen passwords, impossible travel and midnight bulk downloads hide inside.

## Your goal

Deliver the 100 sign-ins most worth a human's time, each with a reason.

## Raw data

- [`data/login_events.csv`](data/login_events.csv): 9,000 sign-ins: user, hour, failed attempts before success, download size, new device, km from usual place, apps opened.

## Deliver

predictions.csv with columns event_id, anomaly_score (higher = stranger), one row per event.

- [ ] No labels: two detectors compared
- [ ] Features that compare a login with that user's own habit
- [ ] A reason column a security officer can read
- [ ] A statement of what your queue cannot catch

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
cd labs/challenge-3b-login-anomalies
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py          # the app your prompt produced
```

```bash
python3 check.py
```

All data is synthetic and built for training.
