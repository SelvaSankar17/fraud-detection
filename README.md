# 🛡️ Financial Fraud Detection & Risk Intelligence System

**Live demo:** [https://fraud-detection-amszgjcjpgftchp24yrrwk.streamlit.app/](https://fraud-detection-amszgjcjpgftchp24yrrwk.streamlit.app/)

ML-based fraud detection prototype on the synthetic **PaySim** dataset, with SHAP explainability and a Streamlit app.
> PaySim is synthetic data, so this is a real-world-inspired prototype, not a production bank system.

## Features
- Fraud analytics dashboard
- Single transaction prediction (probability + Low/Medium/High risk)
- SHAP explanations (global + per transaction)
- Bulk CSV monitoring with downloadable results

## Project structure
```
data/        dataset + processed files (not committed)
notebooks/   01 EDA & features, 02 models & tuning, 03 SHAP
src/         shared feature engineering (used by notebooks AND app)
models/      saved model (fraud_model.joblib)
app/app.py   Streamlit application
```

## How to run
1. `pip install -r requirements.txt`
2. Download PaySim from Kaggle into `data/`
3. Run notebooks 01 → 02 → 03 (from the `notebooks/` folder)
4. From the project root: `streamlit run app/app.py`

## ML approach
- Models compared: Logistic Regression, Decision Tree, Random Forest, XGBoost
- Imbalance handled with class weights / `scale_pos_weight`
- Metrics: Precision, Recall, F1, ROC-AUC, **PR-AUC**, confusion matrix
- Leakage avoided: `isFlaggedFraud`, name columns dropped; test set untouched during tuning
