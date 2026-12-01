import numpy as np
import pandas as pd
import pytest

from matcha_ai.models.regression import (
    build_regression_pipeline,
)

TEST_FEATURES = [
    "artist",
    "scheduled_start_min",
    "same_tour_previous_median",
    "same_tour_history_exists",
]


@pytest.fixture
def training_data():
    X = pd.DataFrame(
        {
            "artist": ["A", "A", "B", "B"],
            "scheduled_start_min": [
                1000,
                1100,
                1100,
                1200,
            ],
            "same_tour_previous_median": [
                np.nan,
                180,
                200,
                220,
            ],
            "same_tour_history_exists": [
                0,
                1,
                1,
                1,
            ],
        }
    )

    y = pd.Series([180, 200, 220, 240])

    return X, y


@pytest.mark.parametrize(
    "model_name",
    ["ridge", "random_forest"],
)
def test_model_prediction(model_name, training_data):
    X, y = training_data

    pipeline = build_regression_pipeline(
        model_name,
        TEST_FEATURES,
    )

    pipeline.fit(X, y)

    predictions = pipeline.predict(X)

    assert len(predictions) == len(X)
    assert np.isfinite(predictions).all()
    assert (predictions > 0).all()


@pytest.mark.parametrize(
    "model_name",
    ["ridge", "random_forest"],
)
def test_unknown_artist(model_name, training_data):
    X, y = training_data

    pipeline = build_regression_pipeline(
        model_name,
        TEST_FEATURES,
    )

    pipeline.fit(X, y)

    new_data = X.iloc[[0]].copy()
    new_data["artist"] = "Unknown"

    predictions = pipeline.predict(new_data)

    assert len(predictions) == 1
    assert np.isfinite(predictions).all()


@pytest.mark.parametrize(
    "model_name",
    ["ridge", "random_forest"],
)
def test_all_missing_feature(model_name, training_data):
    X, y = training_data

    X["same_tour_previous_median"] = np.nan
    X["same_tour_history_exists"] = 0

    pipeline = build_regression_pipeline(
        model_name,
        TEST_FEATURES,
    )

    pipeline.fit(X, y)

    preprocessor = pipeline.named_steps["preprocessor"]

    transformed = preprocessor.transform(X)

    names = preprocessor.get_feature_names_out()

    assert "numeric__same_tour_previous_median" in names
    assert np.isfinite(transformed).all()

    predictions = pipeline.predict(X)

    assert np.isfinite(predictions).all()


def test_imputer_uses_training_data(training_data):
    X, y = training_data

    pipeline = build_regression_pipeline(
        "ridge",
        TEST_FEATURES,
    )

    pipeline.fit(X, y)

    imputer = (
        pipeline.named_steps["preprocessor"]
        .named_transformers_["numeric"]
        .named_steps["imputer"]
    )

    original_stats = imputer.statistics_.copy()

    np.testing.assert_allclose(
        original_stats,
        [1100, 200],
    )

    validation = X.iloc[[0, 1]].copy()

    validation["scheduled_start_min"] = [
        500,
        600,
    ]

    validation["same_tour_previous_median"] = [
        9999,
        np.nan,
    ]

    pipeline.predict(validation)

    np.testing.assert_array_equal(
        imputer.statistics_,
        original_stats,
    )


def test_scaler_configuration():
    ridge = build_regression_pipeline(
        "ridge",
        TEST_FEATURES,
    )

    rf = build_regression_pipeline(
        "random_forest",
        TEST_FEATURES,
    )

    ridge_numeric = ridge.named_steps["preprocessor"].transformers[0][1]

    rf_numeric = rf.named_steps["preprocessor"].transformers[0][1]

    assert "scaler" in ridge_numeric.named_steps
    assert "scaler" not in rf_numeric.named_steps


def test_invalid_feature_columns():
    with pytest.raises(
        ValueError,
        match="Invalid feature columns",
    ):
        build_regression_pipeline(
            "ridge",
            ["artist", "target_elapsed_min"],
        )


def test_invalid_model():
    with pytest.raises(
        ValueError,
        match="Unknown model",
    ):
        build_regression_pipeline("unknown")
