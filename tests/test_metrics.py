import numpy as np
import pandas as pd
import pytest

from matcha_ai.evaluation.metrics import evaluate_service_predictions


def test_evaluate_service_predictions():
    actual = pd.Series([200.0, 200.0, 200.0, 200.0])
    predicted = pd.Series([195.0, 215.0, 160.0, np.nan])

    scores = evaluate_service_predictions(actual, predicted)

    assert scores["n_pred"] == 3
    assert scores["max_abs_error_min"] == 40
    assert scores["within_10min_pct"] == pytest.approx(100 / 3)
    assert scores["within_20min_pct"] == pytest.approx(200 / 3)
    assert scores["underprediction_over_30min_pct"] == pytest.approx(100 / 3)


def test_evaluate_service_predictions_index_mismatch():
    with pytest.raises(ValueError, match="indexes differ"):
        evaluate_service_predictions(pd.Series([200.0]), pd.Series([200.0], index=[1]))
