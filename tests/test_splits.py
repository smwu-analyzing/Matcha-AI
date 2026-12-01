import pandas as pd

from matcha_ai.evaluation.splits import make_time_folds


def test_make_time_folds():
    data = pd.DataFrame(
        {
            "concert_date": pd.date_range("2025-01-01", periods=12).repeat(2),
        }
    )

    folds = make_time_folds(data, n_splits=3)

    assert len(folds) == 3

    for train, val in folds:
        assert train["concert_date"].max() < val["concert_date"].min()
        assert set(train["concert_date"]).isdisjoint(val["concert_date"])
