import pandas as pd
import pytest

from matcha_ai.evaluation.metrics import evaluate_predictions
from matcha_ai.models.baseline import (
    predict_baseline_0,
    predict_baseline_1,
    predict_baseline_2,
)


@pytest.fixture
def train():
    return pd.DataFrame(
        {
            "artist": ["A", "A", "B"],
            "concert_type": ["concert"] * 3,
            "tour_name": ["T1", "T1", "T2"],
            "concert_date": [
                "2025-06-01",
                "2025-06-02",
                "2025-05-01",
            ],
            "target_elapsed_min": [180, 220, 160],
            "confidence_grade": ["A", "B", "A"],
        }
    )


@pytest.fixture
def concert():
    return pd.DataFrame(
        {
            "artist": ["A"],
            "concert_type": ["concert"],
            "tour_name": ["T1"],
            "concert_date": ["2025-06-03"],
            "official_runtime_min": [150],
        }
    )


def test_baseline_0(concert):
    assert predict_baseline_0(concert).iloc[0] == 150

    concert["official_runtime_min"] = float("nan")

    assert pd.isna(predict_baseline_0(concert).iloc[0])


def test_baseline_1(concert, train):
    prediction = predict_baseline_1(concert, train)

    assert prediction.iloc[0] == 200


def test_baseline_1_unknown_artist(concert, train):
    concert["artist"] = "Unknown"

    prediction = predict_baseline_1(concert, train)

    assert prediction.iloc[0] == 180


def test_baseline_1_empty_train(concert, train):
    prediction = predict_baseline_1(concert, train.iloc[:0])

    assert prediction.iloc[0] == 150


def test_baseline_2(concert, train):
    prediction = predict_baseline_2(concert, train, train)

    assert prediction.iloc[0] == 200


def test_baseline_2_fallback(concert, train):
    concert["tour_name"] = "New Tour"

    prediction = predict_baseline_2(concert, train, train)

    assert prediction.iloc[0] == 200


def test_baseline_2_sequential_update(concert, train):
    concert["concert_date"] = "2025-06-04"

    new_record = train.iloc[[0]].copy()
    new_record["concert_date"] = "2025-06-03"
    new_record["target_elapsed_min"] = 240

    history = pd.concat(
        [train, new_record],
        ignore_index=True,
    )

    prediction = predict_baseline_2(concert, train, history)

    assert prediction.iloc[0] == 220


def test_evaluate_predictions():
    actual = pd.Series([200, 180, 220])
    predicted = pd.Series([180, 200, float("nan")])

    scores = evaluate_predictions(actual, predicted)

    assert scores["n_total"] == 3
    assert scores["n_pred"] == 2
    assert scores["mae"] == 20
    assert scores["rmse"] == 20
    assert scores["coverage_pct"] == pytest.approx(100 * 2 / 3)
    assert scores["underprediction_pct"] == 50
    assert scores["mean_underprediction_min"] == 20
