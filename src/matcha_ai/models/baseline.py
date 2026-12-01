import pandas as pd

from matcha_ai.features.concert import (
    TARGET,
    build_history_features,
)


def predict_baseline_0(data):
    runtime = pd.to_numeric(
        data["official_runtime_min"],
        errors="raise",
    ).astype(float)

    invalid = runtime.notna() & ~runtime.between(0, float("inf"), inclusive="neither")

    if invalid.any():
        raise ValueError("Invalid official runtime")

    return runtime.rename("baseline_0")


def predict_baseline_1(data, train):
    targets = pd.to_numeric(
        train[TARGET],
        errors="raise",
    )

    if not targets.between(0, float("inf"), inclusive="neither").all():
        raise ValueError("Invalid training target")

    records = train.assign(**{TARGET: targets})

    group_medians = (
        records.groupby(["artist", "concert_type"])[TARGET].median().to_dict()
    )

    overall_median = targets.median()

    values = [
        group_medians.get(
            (artist, concert_type),
            overall_median,
        )
        for artist, concert_type in zip(
            data["artist"],
            data["concert_type"],
        )
    ]

    predictions = pd.Series(
        values,
        index=data.index,
        dtype=float,
        name="baseline_1",
    )

    if predictions.isna().any():
        predictions = predictions.fillna(predict_baseline_0(data))

    return predictions


def predict_baseline_2(data, train, history):
    history_features = build_history_features(
        data,
        history,
    )

    same_tour = history_features["same_tour_previous_median"]

    fallback = predict_baseline_1(data, train)

    return same_tour.fillna(fallback).rename("baseline_2")


MIN_FINAL_CORRECTION_SAMPLES = 3


def _final_show_mask(data):
    flag = (
        data["is_final_show"]
        .astype("string")
        .str.strip()
        .str.lower()
        .map({"true": True, "false": False})
    )

    if flag.isna().any():
        raise ValueError("is_final_show must be True or False")

    return flag.astype(bool)


def fit_final_show_correction(train):
    records = (
        train[train["confidence_grade"].isin(["A", "B"])].copy().reset_index(drop=True)
    )

    if records.empty:
        return 0.0, 0

    history_features = build_history_features(
        records,
        records,
    )

    eligible = _final_show_mask(records) & history_features[
        "same_tour_history_exists"
    ].eq(1)

    actual = pd.to_numeric(
        records.loc[eligible, TARGET],
        errors="raise",
    )

    predicted = history_features.loc[
        eligible,
        "same_tour_previous_median",
    ]

    residuals = actual - predicted

    n_samples = len(residuals)

    if n_samples < MIN_FINAL_CORRECTION_SAMPLES:
        return 0.0, n_samples

    return float(residuals.median()), n_samples


def predict_baseline_3(data, train, history, correction):
    base = predict_baseline_2(
        data,
        train,
        history,
    )

    history_features = build_history_features(
        data,
        history,
    )

    eligible = _final_show_mask(data) & history_features["same_tour_history_exists"].eq(
        1
    )

    predictions = base.copy()

    predictions.loc[eligible] += correction

    return predictions.rename("baseline_3")
