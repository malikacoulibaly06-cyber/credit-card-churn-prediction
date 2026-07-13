import numpy as np
import pandas as pd
import pytest

from churn_model.core import (
    encode_churn_target,
    evaluate_classifier,
    compare_models,
    top_feature_importances,
)


def test_encode_churn_target_maps_correctly():
    df = pd.DataFrame({"Attrition_Flag": ["Existing Customer", "Attrited Customer", "Existing Customer"], "X": [1, 2, 3]})
    out = encode_churn_target(df, "Attrition_Flag", "Attrited Customer")
    assert "Attrition_Flag" not in out.columns
    assert list(out["Target"]) == [0, 1, 0]


def test_evaluate_classifier_perfect_predictions():
    y_true = np.array([0, 1, 1, 0, 1])
    y_pred = y_true.copy()
    y_prob = y_true.astype(float)
    result = evaluate_classifier("perfect", y_true, y_pred, y_prob)
    assert result["accuracy"] == pytest.approx(1.0)
    assert result["roc_auc"] == pytest.approx(1.0)
    assert result["model"] == "perfect"


def test_compare_models_sorts_by_auc_desc():
    results = [
        {"model": "A", "precision": 0.5, "accuracy": 0.5, "recall": 0.5, "f1": 0.5, "roc_auc": 0.7},
        {"model": "B", "precision": 0.5, "accuracy": 0.5, "recall": 0.5, "f1": 0.5, "roc_auc": 0.9},
    ]
    table = compare_models(results)
    assert list(table.index) == ["B", "A"]


def test_top_feature_importances_returns_top_n_ascending():
    importances = [0.5, 0.1, 0.3, 0.05, 0.9]
    names = ["a", "b", "c", "d", "e"]
    top = top_feature_importances(importances, names, top_n=3)
    assert list(top.index) == ["c", "a", "e"]
    assert top.is_monotonic_increasing
