# Demo 4A: Neural network: predict machine failure

Topic 4 · about 30 minutes

A CNC shop scraps expensive parts when a spindle fails mid-cut. 12,000 past runs record what the machine felt just before.

## What this shows

Neurons, layers, activation, forward pass, cross-entropy loss, back-propagation, epochs, learning rate, train-validation-test and early stopping.

## Raw data

- [`data/cnc_runs.csv`](data/cnc_runs.csv): 12,000 runs: air and process temperature, spindle speed, torque, tool wear, vibration, failure (7%). Some vibration values are blank.

## Run it

```bash
cd labs/demo-4a-machine-failure-neural-net
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Your browser opens at http://localhost:8501.

## Try this

1. Tab 2: 2 neurons, then 32+16. Compare the loss curves.
2. Set 128+64, alpha 0.00001, 150 epochs. Where does validation loss turn upwards?
3. Try learning rate 0.1. Describe the curve.
4. Tab 3: choose a threshold and read the confusion matrix.
5. Tab 4: does the network beat the straight line? Does it beat the forest?

## Rebuild it yourself

[PROMPTS.md](PROMPTS.md) holds the prompts that describe this app. Use them in your AI coding assistant in an empty folder with a copy of `data/`, then compare what you get with `app.py`. Read the code before you trust a number.

All data is synthetic and built for training.
