import pandas as pd
import pytest

from matcha_ai.features.concert import (
    FEATURE_COLUMNS,
    TARGET,
    build_features,
    parse_final_flag,
)


@pytest.fixture
def history():
    return pd.DataFrame(
        {
            "artist": ["Sample"] * 6,
            "tour_name": ["A", "B", "B", "B", "B", "B"],
            "concert_date": [
                "2025-01-01",
                "2025-06-01",
                "2025-06-02",
                "2025-06-03",
                "2025-06-04",
                "2025-05-31",
            ],
            TARGET: [160, 180, 200, 900, 1000, 100],
            "confidence_grade": ["A", "A", "B", "A", "A", "C"],
        }
    )


@pytest.fixture
def concert():
    return pd.DataFrame(
        {
            "artist": ["Sample"],
            "tour_name": ["B"],
            "concert_date": ["2025-06-03"],
            "concert_type": ["concert"],
            "scheduled_start": ["19:00"],
            "official_runtime_min": [180],
            "show_sequence": [3],
            "is_final_show": [True],
        }
    )


def test_history_features(history, concert):
    X = build_features(concert, history)

    assert X.loc[0, "same_tour_previous_median"] == 190
    assert X.loc[0, "artist_previous_tour_median"] == 160
    assert X.loc[0, "same_tour_history_exists"] == 1
    assert X.loc[0, "artist_history_exists"] == 1


def test_no_future_leakage(history, concert):
    before = build_features(concert, history)

    changed = history.copy()
    changed.loc[changed["concert_date"] >= "2025-06-03", TARGET] = 1
    after = build_features(concert, changed)

    pd.testing.assert_frame_equal(before, after)


def test_sequential_history_update(history, concert):
    next_concert = concert.copy()
    next_concert["concert_date"] = "2025-06-04"
    next_concert["show_sequence"] = 4

    before = build_features(concert, history)
    after = build_features(next_concert, history)

    assert before.loc[0, "same_tour_previous_median"] == 190
    assert after.loc[0, "same_tour_previous_median"] == 200


def test_cold_start(history, concert):
    concert["artist"] = "New Artist"

    X = build_features(concert, history)

    assert pd.isna(X.loc[0, "same_tour_previous_median"])
    assert pd.isna(X.loc[0, "artist_previous_tour_median"])
    assert X.loc[0, "same_tour_history_exists"] == 0
    assert X.loc[0, "artist_history_exists"] == 0


def test_feature_columns(history, concert):
    X = build_features(concert, history)

    assert list(X.columns) == FEATURE_COLUMNS
    assert TARGET not in X.columns


@pytest.mark.parametrize("value", ["yes", None])
def test_invalid_final_flag(history, concert, value):
    concert["is_final_show"] = [value]

    with pytest.raises(ValueError, match="is_final_show"):
        build_features(concert, history)


@pytest.mark.parametrize(
    "value, expected",
    [
        (True, True),
        (False, False),
        (" TRUE ", True),
        ("false", False),
    ],
)
def test_parse_final_flag(value, expected):
    result = parse_final_flag(pd.Series([value]))

    assert bool(result.iloc[0]) is expected


@pytest.mark.parametrize(
    "value",
    ["yes", "", None],
)
def test_parse_final_flag_invalid(value):
    with pytest.raises(ValueError, match="is_final_show"):
        parse_final_flag(pd.Series([value]))
