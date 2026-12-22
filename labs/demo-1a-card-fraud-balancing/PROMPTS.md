## Prompts for Demo 1A

Copy one prompt at a time, run the result, check it, then send the next.

### Prompt 1: Build the app

```text
Build a Streamlit app for credit-card fraud detection from data/card_transactions.csv (target is_fraud, about 1.5% positive).
Split 60/20/20 stratified into train, validation and test. Fit imputation, scaling and one-hot encoding on train only.
Let me pick Logistic Regression, Decision Tree, SVM, Random Forest or XGBoost, and a balancing method: none, class weights, random over-sampling, random under-sampling or SMOTE, applied to the training split only.
Show confusion matrix, precision, recall, F1, ROC-AUC, PR-AUC, ROC and PR curves and a threshold slider that starts at the best-F1 validation threshold. Report test scores.
```

### Prompt 2: Make it compare

```text
Add a tab that trains one algorithm with every balancing method and shows the scores side by side as a table and grouped bar chart, then another that compares all five algorithms with and without SMOTE.
```

### Prompt 3: Challenge the result

```text
Add a checkbox that deliberately balances the data before splitting and shows both sets of test scores side by side. Explain on screen why the leaked score is wrong.
```

**Before you accept any code:** is the split made before anything is fitted? Which split produced the number on screen? Does the chart match the table?
