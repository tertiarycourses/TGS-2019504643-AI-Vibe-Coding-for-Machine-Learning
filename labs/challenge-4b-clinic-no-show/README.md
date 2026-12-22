# Challenge 4B: Which patients will miss their appointment?

Topic 4 · about 30 minutes · **you write the prompts**

A polyclinic loses one slot in five to no-shows. Staff can phone 15% of patients the day before.

## Your goal

Train a dense neural network, compare it with one classic model and score the upcoming appointments.

## Raw data

- [`data/appointments_train.csv`](data/appointments_train.csv): 7,200 past appointments with no_show (0/1).
- [`data/appointments_to_score.csv`](data/appointments_to_score.csv): 1,800 upcoming appointments, no answer column.

## Deliver

predictions.csv with columns appointment_id, no_show_probability.

- [ ] Train, validation and test (or cross-validation) with a loss curve
- [ ] One cure for overfitting applied and shown to help or not
- [ ] Confusion matrix at the threshold that matches the phoning capacity
- [ ] Two features you would not use, and why (fairness)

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
cd labs/challenge-4b-clinic-no-show
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py          # the app your prompt produced
```

```bash
python3 check.py
```

All data is synthetic and built for training.
