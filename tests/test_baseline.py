import pandas as pd
import pytest

from matcha_ai.evaluation.metrics import evaluate_predictions
from matcha_ai.models.baseline import (
    fit_final_show_correction,
    predict_baseline_0,
    predict_baseline_1,
    predict_baseline_2,
    predict_baseline_3,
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


def test_baseline_0_invalid_runtime(concert):
    concert["official_runtime_min"] = -150

    with pytest.raises(ValueError, match="Invalid official runtime"):
        predict_baseline_0(concert)


def test_evaluate_predictions_index_mismatch():
    actual = pd.Series([180, 200], index=[0, 1])
    predicted = pd.Series([180, 200], index=[1, 2])

    with pytest.raises(ValueError, match="indexes differ"):
        evaluate_predictions(actual, predicted)


@pytest.fixture
def correction_train():
    return pd.DataFrame(
        {
            "artist": ["A"] * 6,
            "concert_type": ["concert"] * 6,
            "tour_name": ["T1", "T1", "T2", "T2", "T3", "T3"],
            "concert_date": [
                "2025-01-01",
                "2025-01-02",
                "2025-02-01",
                "2025-02-02",
                "2025-03-01",
                "2025-03-02",
            ],
            "target_elapsed_min": [
                180,
                200,
                200,
                230,
                210,
                250,
            ],
            "confidence_grade": ["A"] * 6,
            "is_final_show": [
                False,
                True,
                False,
                True,
                False,
                True,
            ],
        }
    )


def test_fit_final_show_correction(correction_train):
    correction, n_samples = fit_final_show_correction(correction_train)

    assert correction == 30
    assert n_samples == 3


def test_final_correction_insufficient_samples(
    correction_train,
):
    correction, n_samples = fit_final_show_correction(correction_train.iloc[:4])

    assert correction == 0
    assert n_samples == 2


def test_final_correction_excludes_grade_c(
    correction_train,
):
    extra = correction_train.iloc[[-1]].copy()

    extra["concert_date"] = "2025-03-03"
    extra["confidence_grade"] = "C"
    extra["target_elapsed_min"] = 500

    records = pd.concat(
        [correction_train, extra],
        ignore_index=True,
    )

    correction, n_samples = fit_final_show_correction(records)

    assert correction == 30
    assert n_samples == 3


@pytest.mark.parametrize(
    "is_final, tour_name, expected",
    [
        (True, "T1", 230),
        (False, "T1", 200),
        (True, "New Tour", 200),
    ],
)
def test_baseline_3_application(
    concert,
    train,
    is_final,
    tour_name,
    expected,
):
    concert["is_final_show"] = is_final
    concert["tour_name"] = tour_name

    prediction = predict_baseline_3(
        concert,
        train,
        train,
        correction=30,
    )

    assert prediction.iloc[0] == expected


def test_baseline_3_no_future_leakage(concert, train):
    concert["is_final_show"] = True

    extra = pd.concat(
        [train.iloc[[0]], train.iloc[[0]]],
        ignore_index=True,
    )

    extra["concert_date"] = [
        "2025-06-03",
        "2025-06-04",
    ]

    extra["target_elapsed_min"] = 1

    history = pd.concat(
        [train, extra],
        ignore_index=True,
    )

    original = predict_baseline_3(
        concert,
        train,
        train,
        correction=30,
    )

    modified = predict_baseline_3(
        concert,
        train,
        history,
        correction=30,
    )

    assert original.iloc[0] == 230

    pd.testing.assert_series_equal(
        original,
        modified,
    )
