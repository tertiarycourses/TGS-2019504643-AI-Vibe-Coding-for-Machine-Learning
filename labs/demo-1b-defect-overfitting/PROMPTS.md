## Prompts for Demo 1B

Copy one prompt at a time, run the result, check it, then send the next.

### Prompt 1: Show the problem

```text
Using data/pcb_inspection.csv, build a Streamlit app that predicts defect with logistic regression on polynomial features of degree 1 to 3, with no regularisation.
Split 40% train, 30% validation, 30% test. Plot train and validation cross-entropy loss against degree and label each setting as underfitting, good fit or overfitting.
```

### Prompt 2: Fix it

```text
Add L1 and L2 regularisation with a slider for C. Show the number of weights set to zero and the total weight size, and a chart of validation loss against C for both penalties. Choose C on validation and report the test score once.
```

### Prompt 3: Second model

```text
Add a decision-tree tab with a depth slider and a chart of train and validation F1 for depth 1 to 15.
```

**Before you accept any code:** is the split made before anything is fitted? Which split produced the number on screen? Does the chart match the table?
