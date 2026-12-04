import numpy as np
import pandas as pd
import pytest

from matcha_ai.features.concert import TARGET, build_cold_start_features
from matcha_ai.models.point_in_time import fold_baselines, point_in_time_baselines


def make_record(record_id, date, target, tour="T1", sequence=1, final="False", grade="A"):
    return {
        "record_id": record_id,
        "artist": "A",
        "concert_type": "concert",
        "tour_name": tour,
        "concert_date": pd.Timestamp(date),
        "scheduled_start": "18:00",
        "official_runtime_min": np.nan,
        TARGET: target,
        "show_sequence": sequence,
        "is_final_show": final,
        "confidence_grade": grade,
    }


@pytest.fixture
def records():
    return pd.DataFrame(
        [
            make_record("R1", "2024-01-01", 200, tour="T0"),
            make_record("R2", "2024-01-02", 230, tour="T0", sequence=2, final="True"),
            make_record("R3", "2024-02-01", 210),
            make_record("R4", "2024-02-01", 215, tour="T2"),
            make_record("R5", "2024-02-02", 220, sequence=2),
            make_record("R6", "2024-02-03", 240, sequence=3, final="True"),
        ]
    )


def test_current_and_future_targets_do_not_change_features(records):
    base = point_in_time_baselines(records, records)

    changed = records.copy()
    changed.loc[changed["record_id"].isin(["R3", "R4", "R5", "R6"]), TARGET] = 999

    altered = point_in_time_baselines(changed, changed)

    pd.testing.assert_frame_equal(base.loc[[2, 3]], altered.loc[[2, 3]])


def test_past_targets_change_features(records):
    base = point_in_time_baselines(records, records)

    changed = records.copy()
    changed.loc[changed["record_id"] == "R1", TARGET] = 100

    altered = point_in_time_baselines(changed, changed)

    assert not np.isclose(base.loc[2, "baseline_1"], altered.loc[2, "baseline_1"])


def test_first_date_has_no_baseline(records):
    baselines = point_in_time_baselines(records, records)

    assert baselines.loc[0].isna().all()


def test_grade_c_is_not_used(records):
    weak = records.assign(confidence_grade="C", record_id=lambda data: data["record_id"] + "C")
    weak[TARGET] = 999

    mixed = pd.concat([records, weak], ignore_index=True)

    pd.testing.assert_frame_equal(
        point_in_time_baselines(records, records),
        point_in_time_baselines(records, mixed),
    )


def test_same_tour_history_is_sequential(records):
    baselines = point_in_time_baselines(records, records)

    assert baselines.loc[4, "baseline_2"] == 210
    assert baselines.loc[5, "baseline_2"] == 215


def test_fold_baselines_use_train_statistics(records):
    train = records.iloc[:2]
    data = records.iloc[2:]

    baselines = fold_baselines(data, train, records)

    assert baselines.loc[3, "baseline_1"] == 215
    assert baselines.loc[5, "baseline_2"] == 215


def test_cold_start_features_use_only_past(records):
    features = build_cold_start_features(records, records)

    changed = records.copy()
    changed.loc[changed["record_id"].isin(["R3", "R4", "R5", "R6"]), TARGET] = 999

    pd.testing.assert_frame_equal(
        features.loc[[2, 3]],
        build_cold_start_features(changed, changed).loc[[2, 3]],
    )
    assert features.loc[2, "artist_previous_first_show_median"] == 200
    assert features.loc[2, "artist_type_previous_median"] == 215
