## Prompts for Demo 1C

Copy one prompt at a time, run the result, check it, then send the next.

### Prompt 1: Build the app

```text
Build a Streamlit app that predicts resale_price_sgd from data/resale_flats.csv with Linear Regression, Ridge, Lasso, Decision Tree, Random Forest and XGBoost.
Keep all preprocessing inside a scikit-learn Pipeline. Show train and test MAE, RMSE and R2, an actual-vs-predicted plot and a residual plot.
```

### Prompt 2: Make it usable

```text
Add a tab where I enter one flat's details and see every model's estimate, with the spread between them.
```

**Before you accept any code:** is the split made before anything is fitted? Which split produced the number on screen? Does the chart match the table?
