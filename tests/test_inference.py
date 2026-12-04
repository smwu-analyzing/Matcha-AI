import joblib
import numpy as np
import pandas as pd
import pytest

from matcha_ai.features.concert import TARGET
from matcha_ai.inference import load_model, predict_end_times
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
            "is_final_show": [False, False, True] * (len(dates) // 3),
            "confidence_grade": grade,
        }
    )


@pytest.fixture
def model():
    trusted = make_records("AB", "A", pd.date_range("2024-01-01", periods=12, freq="3D"), "X", 200)
    grade_c = make_records("C", "C", pd.date_range("2023-01-01", periods=6, freq="3D"), "Y", 180)

    fitted = WeightedHybridModel().fit(trusted, grade_c, quantile_residuals=np.arange(-10, 21))
    fitted.model_version = "test-version"

    return fitted


def concert(**overrides):
    record = {
        "concert_id": "c1",
        "artist": "NEW",
        "concert_type": "concert",
        "tour_name": "NEW-T0",
        "concert_date": "2024-03-01",
        "scheduled_start": "22:30",
        "show_sequence": 1,
        "is_final_show": False,
    }
    record.update(overrides)
    return record


def test_cold_start_prediction(model):
    [result] = predict_end_times(model, concert())

    assert result["same_tour_history_exists"] is False
    assert result["prediction_method"] == "ridge_cold_start"
    assert result["ml_weight"] == 1.0
    assert result["model_version"] == "test-version"
    assert result["p50_elapsed_min"] <= result["p80_elapsed_min"] <= result["p90_elapsed_min"]


def test_end_time_crosses_midnight(model):
    [result] = predict_end_times(model, concert())

    assert result["p50_end_time"].startswith("2024-03-02T")
    assert result["p50_end_time"].endswith("+09:00")


def test_history_is_used(model):
    history = [
        {
            "artist": "NEW",
            "concert_type": "concert",
            "tour_name": "NEW-T0",
            "concert_date": "2024-02-28",
            "scheduled_start": "18:00",
            "show_sequence": 1,
            "is_final_show": False,
            "elapsed_min": 190,
        }
    ]

    [result] = predict_end_times(model, concert(show_sequence=2), history)

    assert result["same_tour_history_exists"] is True
    assert result["ml_weight"] == 0.25


def test_same_day_history_is_ignored(model):
    history = [
        {
            "artist": "NEW",
            "concert_type": "concert",
            "tour_name": "NEW-T0",
            "concert_date": "2024-03-01",
            "scheduled_start": "18:00",
            "show_sequence": 1,
            "is_final_show": False,
            "elapsed_min": 190,
        }
    ]

    [result] = predict_end_times(model, concert(), history)

    assert result["same_tour_history_exists"] is False


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"artist": None}, "Missing fields"),
        ({"concert_date": "2024/03/01"}, "does not match format"),
        ({"scheduled_start": "25:00"}, "does not match format"),
        ({"show_sequence": 0}, "show_sequence"),
        ({"is_final_show": "yes"}, "is_final_show"),
        ({"official_runtime_min": -10}, "official_runtime_min"),
    ],
)
def test_invalid_input(model, overrides, message):
    with pytest.raises(ValueError, match=message):
        predict_end_times(model, concert(**overrides))


def test_empty_input(model):
    with pytest.raises(ValueError, match="At least one"):
        predict_end_times(model, [])


def test_joblib_round_trip(model, tmp_path):
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)

    assert predict_end_times(load_model(path), concert()) == predict_end_times(model, concert())


def test_load_model_rejects_other_objects(tmp_path):
    path = tmp_path / "other.joblib"
    joblib.dump({"not": "a model"}, path)

    with pytest.raises(TypeError):
        load_model(path)
