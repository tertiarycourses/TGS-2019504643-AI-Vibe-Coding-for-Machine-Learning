# Challenge 5C: Teach an agent when to restock

Topic 5 · about 30 minutes · **you write the prompts**

A minimart reorders one fast-moving item each evening. Delivery arrives next morning. Each unit sold earns S$3, each unit held overnight costs S$0.20, each lost sale costs S$2, each order costs S$8.

## Your goal

Build your own Gymnasium environment from the demand file, train an agent and beat a simple rule.

## Raw data

- [`data/daily_demand.csv`](data/daily_demand.csv): 730 days of demand for one item, with weekday. Weekends and late December sell more.

## Deliver

predictions.csv with columns stock_level, weekday, order_quantity (your policy as a table), plus the profit of your agent and of the rule on the last 120 days.

- [ ] State, actions and reward written down before any code
- [ ] Train on days 1-610, test on days 611-730
- [ ] A baseline rule such as 'order up to 40 units'
- [ ] A plot of profit per episode, and what happens when you change the discount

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
cd labs/challenge-5c-inventory-restock
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py          # the app your prompt produced
```

```bash
python3 check.py
```

All data is synthetic and built for training.
