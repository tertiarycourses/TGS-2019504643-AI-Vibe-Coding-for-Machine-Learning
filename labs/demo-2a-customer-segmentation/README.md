# Demo 2A: Customer segmentation: K-Means, elbow, hierarchy, neighbours

Topic 2 · about 25 minutes

A retailer has 3,000 members and one generic newsletter. Marketing wants a few groups it can treat differently.

## What this shows

Scaling, K-Means, the elbow method, silhouette, hierarchical clustering with dendrograms, nearest-neighbour search.

## Raw data

- [`data/members.csv`](data/members.csv): 3,000 members: age, income, annual spend, visits per month, basket size, online share, days since last purchase. No labels.

## Run it

```bash
cd labs/demo-2a-customer-segmentation
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Your browser opens at http://localhost:8501.

## Try this

1. Tab 2: read the elbow and the silhouette. Which k do you choose, and why?
2. Untick 'Scale features first'. What happened to the clusters?
3. Tab 3: name every segment and give each one action.
4. Tab 4: compare Ward and single linkage. Cut the tree at your k.
5. Tab 5: find lookalikes of a top spender.

## Rebuild it yourself

[PROMPTS.md](PROMPTS.md) holds the prompts that describe this app. Use them in your AI coding assistant in an empty folder with a copy of `data/`, then compare what you get with `app.py`. Read the code before you trust a number.

All data is synthetic and built for training.
