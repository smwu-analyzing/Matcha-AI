import numpy as np
import pandas as pd
import pytest

from matcha_ai.evaluation.oof import predict_regression_oof
from matcha_ai.evaluation.splits import make_time_folds
from matcha_ai.features.concert import TARGET


def make_records(prefix, grade, dates, artist):
    return pd.DataFrame(
        {
            "record_id": [f"{prefix}{i}" for i in range(len(dates))],
            "artist": artist,
            "concert_type": "concert",
            "tour_name": [f"{artist}-T{i // 2}" for i in range(len(dates))],
            "concert_date": pd.to_datetime(dates),
            "scheduled_start": "18:00",
            "official_runtime_min": np.nan,
            TARGET: [180 + 5 * (i % 4) for i in range(len(dates))],
            "show_sequence": [i % 2 + 1 for i in range(len(dates))],
            "is_final_show": ["False", "True"] * (len(dates) // 2),
            "confidence_grade": grade,
        }
    )


@pytest.fixture
def folds():
    dates = pd.date_range("2024-01-01", periods=8, freq="7D")
    trusted = make_records("AB", "A", dates, "X")

    return make_time_folds(trusted, n_splits=3)


@pytest.fixture
def grade_c():
    dates = pd.date_range("2023-12-04", periods=12, freq="7D")

    return make_records("C", "C", dates, "Y")


def test_ab_only_ignores_grade_c(folds, grade_c):
    without_c, _ = predict_regression_oof(folds, grade_c.iloc[0:0], "ridge", 0)
    with_c, info = predict_regression_oof(folds, grade_c, "ridge", 0)

    pd.testing.assert_series_equal(without_c, with_c)
    assert info["n_train_c"].eq(0).all()


def test_grade_c_after_cutoff_is_unused(folds, grade_c):
    last_cutoff = folds[-1][1]["concert_date"].min()

    changed = grade_c.copy()
    changed.loc[changed["concert_date"] >= last_cutoff, TARGET] = 999

    base, info = predict_regression_oof(folds, grade_c, "ridge", 1.0)
    altered, _ = predict_regression_oof(folds, changed, "ridge", 1.0)

    pd.testing.assert_series_equal(base, altered)

    for fold, (_, fold_val) in enumerate(folds):
        cutoff = fold_val["concert_date"].min()
        assert info.loc[fold, "n_train_c"] == (grade_c["concert_date"] < cutoff).sum()


def test_grade_c_before_cutoff_is_used(folds, grade_c):
    changed = grade_c.copy()
    changed[TARGET] = changed[TARGET] + 100

    base, _ = predict_regression_oof(folds, grade_c, "ridge", 1.0)
    altered, _ = predict_regression_oof(folds, changed, "ridge", 1.0)

    assert not np.allclose(base, altered)


def test_oof_covers_validation_once(folds, grade_c):
    predictions, info = predict_regression_oof(folds, grade_c, "gradient_boosting", 0.5)

    expected = pd.concat([fold_val for _, fold_val in folds]).index

    assert predictions.index.equals(expected)
    assert np.isfinite(predictions).all()
    assert info["n_train_total"].eq(info["n_train_ab"] + info["n_train_c"]).all()


def test_model_params_are_applied(folds, grade_c):
    first, _ = predict_regression_oof(
        folds, grade_c, "gradient_boosting", 1.0, model_params={"model__random_state": 0}
    )
    second, _ = predict_regression_oof(
        folds, grade_c, "gradient_boosting", 1.0, model_params={"model__random_state": 0}
    )

    pd.testing.assert_series_equal(first, second)
