# Demo 3A: Find strange card transactions

Topic 3 · about 25 minutes

Fraud patterns change faster than labels arrive. Your team can investigate only a few hundred of 12,000 payments.

## What this shows

Point, contextual and collective anomalies; z-score, Isolation Forest, Local Outlier Factor, One-Class SVM; alert budget, precision and recall of a queue.

## Raw data

- [`data/card_stream.csv`](data/card_stream.csv): 12,000 payments: amount, hour, km from last payment, hours since last payment, payments in the last hour, online.
- [`data/investigator_findings.csv`](data/investigator_findings.csv): What investigators confirmed later. Use it only to score detectors, never to train them.

## Run it

```bash
cd labs/demo-3a-strange-transactions
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Your browser opens at http://localhost:8501.

## Try this

1. Tab 2: set the alert budget your team can handle and read the top of the queue.
2. Switch detectors. Do the same transactions stay at the top?
3. Tab 3: reveal the findings. Which detector finds card testing? Which misses it?
4. Double the budget. What happens to precision and recall?

## Rebuild it yourself

[PROMPTS.md](PROMPTS.md) holds the prompts that describe this app. Use them in your AI coding assistant in an empty folder with a copy of `data/`, then compare what you get with `app.py`. Read the code before you trust a number.

All data is synthetic and built for training.
