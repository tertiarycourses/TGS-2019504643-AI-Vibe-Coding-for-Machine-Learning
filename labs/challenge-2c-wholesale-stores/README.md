# Challenge 2C: Group 800 stores by what they order

Topic 2 · about 30 minutes · **you write the prompts**

A wholesaler visits 800 shops with the same catalogue. The sales director wants a different offer for each type of shop.

## Your goal

Find the store types, show them in two dimensions and write one offer per type.

## Raw data

- [`data/annual_orders.csv`](data/annual_orders.csv): 800 stores: annual spend in eight categories. Some bakery and frozen values are blank.

## Deliver

predictions.csv with columns store_id, segment; plus a chart of the stores on the first two principal components.

- [ ] A choice of k defended with the elbow plot and silhouette
- [ ] A second clustering method as a cross-check
- [ ] PCA with the variance explained and the meaning of PC1 and PC2
- [ ] A test: do the groups hold when you drop 10% of stores?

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
cd labs/challenge-2c-wholesale-stores
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py          # the app your prompt produced
```

```bash
python3 check.py
```

All data is synthetic and built for training.
