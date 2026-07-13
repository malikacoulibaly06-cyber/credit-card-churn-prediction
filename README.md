# Credit Card Churn Prediction

Research project predicting and explaining credit card customer attrition,
comparing four classifier families and quantifying which behaviors precede
churn. Developed as part of coursework in FINA 4390 (Machine Learning in
Finance).

## What this demonstrates

- End-to-end classification workflow on real consumer-banking data
  (~10k customers, BankChurners dataset): EDA, feature engineering,
  encoding, and stratified train/test splitting
- Model comparison across **Logistic Regression** (with heteroscedasticity-
  robust standard errors via `statsmodels`), **Random Forest**
  (`GridSearchCV`-tuned), **AdaBoost** (class-balanced base learners), and
  **XGBoost**
- Handling class imbalance (~16% churn rate) via class weighting
- **Cross-validation** and overfitting/underfitting diagnostics
- Feature-importance analysis translated into a business-facing
  "behavioral profile" of customers likely to churn
- Refactoring the modeling notebook's evaluation logic into small, tested
  functions (`src/churn_model/core.py`) so metric computation and model
  comparison are consistent and independently verifiable

## Layout

```
src/churn_model/core.py   Target encoding, metric evaluation, model comparison, feature importance
tests/test_core.py        pytest suite (synthetic labels/predictions)
churn_prediction_final.ipynb   Full analysis notebook (EDA through business insights)
```

Note: `BankChurners.csv` (the raw dataset) is not included in this repo -
download it from Kaggle ("Credit Card Customers" by Sakshi Goyal) and place
it alongside the notebook to reproduce the analysis.

## Running the tests

```bash
pip install -r requirements.txt
pip install -e .
pytest -v
```

CI runs the suite on every push (`.github/workflows/tests.yml`).
