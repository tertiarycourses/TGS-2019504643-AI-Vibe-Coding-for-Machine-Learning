# Demo 1B: Defect detection: overfitting and regularisation

Topic 1 · about 20 minutes

An electronics line has inspection results for 1,500 circuit boards. About one in five is defective. Six process readings matter; twelve auxiliary sensors record noise.

## What this shows

Underfitting, overfitting, the train-validation gap, cross-entropy loss, L1 and L2 regularisation and the strength setting C.

## Raw data

- [`data/pcb_inspection.csv`](data/pcb_inspection.csv): 1,500 boards: six process readings, 12 auxiliary readings, defect (0/1).

## Run it

```bash
cd labs/demo-1b-defect-overfitting
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Your browser opens at http://localhost:8501.

## Try this

1. Tab 2: degree 1, 2, 3 with no penalty. Note train and validation loss each time.
2. Tab 3: keep degree 2, choose L2 and slide C from 0.001 to 10. Where is validation loss lowest?
3. Switch to L1. How many weights become exactly zero?
4. Press 'Compare none vs L2 vs L1' and record the winner on the TEST split.
5. Tab 4: find the tree depth where validation F1 stops improving.

## Rebuild it yourself

[PROMPTS.md](PROMPTS.md) holds the prompts that describe this app. Use them in your AI coding assistant in an empty folder with a copy of `data/`, then compare what you get with `app.py`. Read the code before you trust a number.

All data is synthetic and built for training.
