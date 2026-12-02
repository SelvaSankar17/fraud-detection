"""Shared feature engineering.
Notebooks AND the Streamlit app both use this file, so training and prediction
always use exactly the same features (no mismatch)."""
import pandas as pd

TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]

FEATURES = [
    "step_hour", "amount",
    "oldbalanceOrg", "newbalanceOrig",
    "oldbalanceDest", "newbalanceDest",
    "errorBalanceOrig", "errorBalanceDest",
] + [f"type_{t}" for t in TYPES]

REQUIRED_COLUMNS = ["type", "amount", "oldbalanceOrg", "newbalanceOrig",
                    "oldbalanceDest", "newbalanceDest"]  # 'step' is optional


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Raw PaySim-style dataframe -> model-ready features.
    Deliberately NOT used: nameOrig, nameDest (IDs), isFlaggedFraud (leakage), isFraud (target)."""
    out = pd.DataFrame(index=df.index)
    step = df["step"] if "step" in df.columns else 0
    out["step_hour"] = step % 24
    out["amount"] = df["amount"]
    out["oldbalanceOrg"] = df["oldbalanceOrg"]
    out["newbalanceOrig"] = df["newbalanceOrig"]
    out["oldbalanceDest"] = df["oldbalanceDest"]
    out["newbalanceDest"] = df["newbalanceDest"]
    # If the numbers add up, these are 0. Fraud often breaks the arithmetic.
    out["errorBalanceOrig"] = df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]
    out["errorBalanceDest"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
    for t in TYPES:
        out[f"type_{t}"] = (df["type"] == t).astype(int)
    return out[FEATURES]


def risk_level(p: float) -> str:
    if p < 0.30:
        return "Low"
    if p < 0.70:
        return "Medium"
    return "High"
