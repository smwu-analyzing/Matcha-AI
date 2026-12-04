import numpy as np
import pandas as pd
import pytest

from matcha_ai.features.concert import TARGET
from matcha_ai.models.hybrid import WeightedHybridModel


def make_records(prefix, grade, dates, artist, base):
    return pd.DataFrame(
        {
            "record_id": [f"{prefix}{i}" for i in range(len(dates))],
            "artist": artist,
            "concert_type": "concert",
            "tour_name": [f"{artist}-T{i // 3}" for i in range(len(dates))],
            "concert_date": pd.to_datetime(dates),
            "scheduled_start": "18:00",
            "official_runtime_min": np.nan,
            TARGET: [base + 5 * (i % 3) for i in range(len(dates))],
            "show_sequence": [i % 3 + 1 for i in range(len(dates))],
            "is_final_show": ["False", "False", "True"] * (len(dates) // 3),
            "confidence_grade": grade,
        }
    )


@pytest.fixture
def trusted():
    return make_records("AB", "A", pd.date_range("2024-01-01", periods=12, freq="3D"), "X", 200)


@pytest.fixture
def grade_c():
    return make_records("C", "C", pd.date_range("2023-01-01", periods=6, freq="3D"), "Y", 180)


@pytest.fixture
def concerts():
    rows = []

    for record_id, artist, tour in [("N1", "X", "X-T3"), ("N2", "Z", "Z-T0")]:
        rows.append(
            {
                "record_id": record_id,
                "artist": artist,
                "concert_type": "concert",
                "tour_name": tour,
                "concert_date": pd.Timestamp("2024-03-01"),
                "scheduled_start": "18:00",
                "official_runtime_min": np.nan,
                TARGET: np.nan,
                "show_sequence": 2,
                "is_final_show": "False",
                "confidence_grade": "A",
            }
        )

    return pd.DataFrame(rows)


def test_weights_follow_history(trusted, grade_c, concerts):
    model = WeightedHybridModel(history_ml_weight=0.25).fit(trusted, grade_c)
    result = model.predict(concerts)

    assert result["same_tour_history_exists"].tolist() == [1, 0]
    assert result["ml_weight"].tolist() == [0.25, 1.0]

    expected = 0.75 * result.loc[0, "baseline_3"] + 0.25 * result.loc[0, "ml_prediction"]

    assert result.loc[0, "p50"] == pytest.approx(expected)
    assert result.loc[1, "p50"] == pytest.approx(result.loc[1, "ml_prediction"])


def test_zero_weight_equals_baseline(trusted, grade_c, concerts):
    result = WeightedHybridModel(history_ml_weight=0.0).fit(trusted, grade_c).predict(concerts)

    assert result.loc[0, "p50"] == pytest.approx(result.loc[0, "baseline_3"])


def test_quantile_columns(trusted, grade_c, concerts):
    model = WeightedHybridModel().fit(trusted, grade_c, quantile_residuals=np.arange(-10, 21))
    result = model.predict(concerts)

    assert (result["p80"] >= result["p50"]).all()
    assert (result["p90"] >= result["p80"]).all()


def test_grade_c_weight_zero_ignores_grade_c(trusted, grade_c, concerts):
    with_c = WeightedHybridModel(c_weight=0.0).fit(trusted, grade_c).predict(concerts)
    without_c = WeightedHybridModel(c_weight=0.0).fit(trusted).predict(concerts)

    pd.testing.assert_frame_equal(with_c, without_c)


def test_rejects_wrong_grades(trusted, grade_c):
    with pytest.raises(ValueError, match="only A and B"):
        WeightedHybridModel().fit(grade_c)

    with pytest.raises(ValueError, match="only grade C"):
        WeightedHybridModel().fit(trusted, trusted)


def test_invalid_weight():
    with pytest.raises(ValueError, match="history_ml_weight"):
        WeightedHybridModel(history_ml_weight=1.5)
