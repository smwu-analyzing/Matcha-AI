import numpy as np
import pandas as pd


def evaluate_predictions(y_true, y_pred):
    if not y_true.index.equals(y_pred.index):
        raise ValueError("Target and prediction indexes differ")

    actual = pd.to_numeric(y_true, errors="raise").astype(float)

    predicted = pd.to_numeric(y_pred, errors="raise").astype(float)

    if not np.isfinite(actual).all():
        raise ValueError("Invalid actual values")

    available = predicted.notna()

    if not np.isfinite(predicted[available]).all():
        raise ValueError("Invalid prediction values")

    errors = actual[available] - predicted[available]
    under = errors[errors > 0]

    n_total = len(actual)
    n_pred = len(errors)

    return {
        "n_total": n_total,
        "n_pred": n_pred,
        "coverage_pct": (n_pred / n_total * 100 if n_total else np.nan),
        "mae": errors.abs().mean(),
        "rmse": np.sqrt(errors.pow(2).mean()),
        "underprediction_pct": ((errors > 0).mean() * 100 if n_pred else np.nan),
        "mean_underprediction_min": under.mean(),
    }
