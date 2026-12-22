# Demo 2B: Wind turbine: compress 24 sensors with PCA

Topic 2 · about 20 minutes

A wind farm logs 24 sensors an hour on one turbine for 90 days. Engineers cannot watch 24 charts; in the last five days a bearing starts to wear.

## What this shows

Correlation and redundancy, eigenvectors and eigenvalues, scree plot, explained variance, projection, reconstruction error.

## Raw data

- [`data/turbine_sensors.csv`](data/turbine_sensors.csv): 2,160 hourly readings: power, speeds, temperatures, vibration, electrical and hydraulic sensors.

## Run it

```bash
cd labs/demo-2b-turbine-pca
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Your browser opens at http://localhost:8501.

## Try this

1. Tab 1: find two blocks of sensors that move together.
2. Tab 2: how many components keep 90% of the variance?
3. Tab 3: name PC1, PC2 and PC3 from their weights.
4. Tab 5: when does the first sustained alarm fire? Which sensors does it blame?
5. Untick 'Standardise sensors first'. Which sensor takes over PC1?

## Rebuild it yourself

[PROMPTS.md](PROMPTS.md) holds the prompts that describe this app. Use them in your AI coding assistant in an empty folder with a copy of `data/`, then compare what you get with `app.py`. Read the code before you trust a number.

All data is synthetic and built for training.
