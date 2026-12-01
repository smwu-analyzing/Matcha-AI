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

    group_medians = records.groupby(["artist", "concert_type"])[TARGET].median().to_dict()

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
