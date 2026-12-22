# Demo 1A: Card fraud: compare algorithms and balancing

Topic 1 · about 25 minutes

A payments team sees 30,000 card transactions a month. 450 are fraud (1.5%). Missing one costs about S$1,200; checking one alert costs about S$15.

## What this shows

Accuracy lies on rare events. Precision, recall, F1, the confusion matrix, ROC and PR curves; class weights, over-sampling, under-sampling and SMOTE; why balancing touches the training split only.

## Raw data

- [`data/card_transactions.csv`](data/card_transactions.csv): 30,000 rows: amount, merchant category, channel, hour, distance from home, payments in 24 h, foreign, new device, card age, is_fraud. Some distances and card ages are blank.

## Run it

```bash
cd labs/demo-1a-card-fraud-balancing
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Your browser opens at http://localhost:8501.

## Try this

1. Tab 1: read the fraud rate. What accuracy does a model score if it never says fraud?
2. Tab 2: Logistic regression with no balancing. Move the threshold and watch precision trade against recall.
3. Tab 3: run 'Compare balancing methods' for two algorithms. Which method gave the best F1? Did PR-AUC move?
4. Tab 3: run 'Compare algorithms'. Pick the model you would ship and the threshold.
5. Tick the leakage trap. Explain in one sentence why the second row is a lie.

## Rebuild it yourself

[PROMPTS.md](PROMPTS.md) holds the prompts that describe this app. Use them in your AI coding assistant in an empty folder with a copy of `data/`, then compare what you get with `app.py`. Read the code before you trust a number.

All data is synthetic and built for training.
