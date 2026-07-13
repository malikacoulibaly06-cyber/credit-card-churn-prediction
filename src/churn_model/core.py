"""Reusable preprocessing and evaluation helpers for binary churn classification.

Extracted from a credit-card attrition modeling project (BankChurners data):
encoding the target and categorical features, computing a consistent set of
classification metrics across multiple model families (Logit, Random Forest,
AdaBoost, XGBoost), and summarizing results for comparison.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    precision_score,
    recall_score,
)


def encode_churn_target(df: pd.DataFrame, target_col: str, churned_label) -> pd.DataFrame:
    """Binary-encode a churn/attrition label column into a 0/1 ``Target`` column.

    Returns a copy of ``df`` with the original target column dropped and a
    new ``Target`` column added (1 = churned/attrited, 0 = retained).
    """
    out = df.copy()
    out["Target"] = (out[target_col] == churned_label).astype(int)
    out = out.drop(columns=[target_col])
    return out


def evaluate_classifier(name: str, y_true, y_pred, y_prob) -> dict:
    """Compute a standard set of classification metrics for model comparison."""
    return {
        "model": name,
        "precision": precision_score(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob),
    }


def compare_models(results: list[dict]) -> pd.DataFrame:
    """Turn a list of ``evaluate_classifier`` outputs into a sorted comparison table."""
    return pd.DataFrame(results).set_index("model").sort_values("roc_auc", ascending=False)


def top_feature_importances(importances, feature_names, top_n: int = 15) -> pd.Series:
    """Return the top-N feature importances as a sorted (ascending) Series for plotting."""
    return pd.Series(importances, index=feature_names).sort_values(ascending=True).tail(top_n)
