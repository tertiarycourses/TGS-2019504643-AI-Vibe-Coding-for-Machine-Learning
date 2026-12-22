## Prompts for Demo 4A

Copy one prompt at a time, run the result, check it, then send the next.

### Prompt 1: Build the network

```text
Using data/cnc_runs.csv, build a Streamlit app with a dense neural network (scikit-learn MLPClassifier) that predicts failure.
Split 60/20/20, scale on train only, train epoch by epoch, plot train and validation cross-entropy, keep the epoch with the lowest validation loss. Sliders for layer sizes, activation, L2 alpha, learning rate and epochs.
```

### Prompt 2: Evaluate like any classifier

```text
Add test accuracy, precision, recall, F1, ROC-AUC, confusion matrix, ROC curve and a threshold slider, then compare against logistic regression and a random forest.
```

**Before you accept any code:** is the split made before anything is fitted? Which split produced the number on screen? Does the chart match the table?
