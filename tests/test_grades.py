import numpy as np
import pandas as pd
import pytest

from matcha_ai.data.grades import (
    build_training_set,
    select_grade_c_before,
    split_by_grade,
    transform_grade_c_target,
)
from matcha_ai.features.concert import TARGET, build_features
from matcha_ai.models.regression import CORE_FEATURES


def make_record(record_id, date, grade, target, artist="A", tour="T1", sequence=1):
    return {
        "record_id": record_id,
        "artist": artist,
        "concert_type": "concert",
        "tour_name": tour,
        "concert_date": pd.Timestamp(date),
        "scheduled_start": "18:00",
        "official_runtime_min": np.nan,
        TARGET: target,
        "show_sequence": sequence,
        "is_final_show": "False",
        "confidence_grade": grade,
    }


@pytest.fixture
def fold_train():
    return pd.DataFrame(
        [
            make_record("AB1", "2024-01-01", "A", 200),
            make_record("AB2", "2024-01-02", "B", 210, sequence=2),
        ]
    )


@pytest.fixture
def grade_c():
    return pd.DataFrame(
        [
            make_record("C1", "2023-12-30", "C", 170, artist="C"),
            make_record("C2", "2024-01-03", "C", 175, artist="C"),
            make_record("C3", "2024-01-05", "C", 180, artist="C"),
            make_record("C4", "2024-01-06", "C", 185, artist="C"),
        ]
    )


def test_split_by_grade(fold_train, grade_c):
    trusted, weak = split_by_grade(pd.concat([fold_train, grade_c], ignore_index=True))

    assert trusted["record_id"].tolist() == ["AB1", "AB2"]
    assert weak["record_id"].tolist() == ["C1", "C2", "C3", "C4"]


def test_split_by_grade_unknown(fold_train):
    fold_train.loc[0, "confidence_grade"] = "D"

    with pytest.raises(ValueError, match="Unknown confidence grade"):
        split_by_grade(fold_train)


def test_select_grade_c_before_excludes_cutoff_date(grade_c):
    selected = select_grade_c_before(grade_c, "2024-01-05")

    assert selected["record_id"].tolist() == ["C1", "C2"]


def test_select_grade_c_before_rejects_other_grades(fold_train):
    with pytest.raises(ValueError, match="Only grade C"):
        select_grade_c_before(fold_train, "2024-01-05")


def test_build_training_set_weights(fold_train, grade_c):
    training = build_training_set(fold_train, grade_c, "2024-01-05", 0.25)

    assert training["record_id"].tolist() == ["AB1", "AB2", "C1", "C2"]
    assert training["sample_weight"].tolist() == [1.0, 1.0, 0.25, 0.25]
    assert "sample_weight" not in fold_train.columns


def test_build_training_set_ab_only(fold_train, grade_c):
    training = build_training_set(fold_train, grade_c, "2024-01-05", 0)

    assert training["record_id"].tolist() == ["AB1", "AB2"]
    assert training["sample_weight"].eq(1.0).all()


@pytest.mark.parametrize("weight", [-0.1, 1.5])
def test_build_training_set_invalid_weight(fold_train, grade_c, weight):
    with pytest.raises(ValueError, match="c_weight"):
        build_training_set(fold_train, grade_c, "2024-01-05", weight)


def test_build_training_set_rejects_late_train(fold_train, grade_c):
    with pytest.raises(ValueError, match="before the cutoff"):
        build_training_set(fold_train, grade_c, "2024-01-02", 1.0)


def test_build_training_set_rejects_grade_c_in_fold_train(fold_train, grade_c):
    mixed = pd.concat([fold_train, grade_c.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="only A and B"):
        build_training_set(mixed, grade_c, "2024-01-05", 1.0)


def test_build_training_set_duplicate_ids(fold_train, grade_c):
    grade_c.loc[0, "record_id"] = "AB1"

    with pytest.raises(ValueError, match="Duplicate record IDs"):
        build_training_set(fold_train, grade_c, "2024-01-05", 1.0)


def test_shuffle_target(grade_c):
    first = transform_grade_c_target(grade_c, "shuffle", seed=0)
    second = transform_grade_c_target(grade_c, "shuffle", seed=0)

    assert sorted(first[TARGET]) == sorted(grade_c[TARGET])
    assert first[TARGET].tolist() == second[TARGET].tolist()
    assert grade_c[TARGET].tolist() == [170, 175, 180, 185]


def test_shuffle_requires_seed(grade_c):
    with pytest.raises(ValueError, match="seed"):
        transform_grade_c_target(grade_c, "shuffle")


def test_constant_and_shift_target(grade_c):
    constant = transform_grade_c_target(grade_c, "constant", reference=205)
    shifted = transform_grade_c_target(grade_c, "shift", shift_min=40)

    assert constant[TARGET].eq(205).all()
    assert shifted[TARGET].tolist() == [210, 215, 220, 225]
    assert grade_c[TARGET].tolist() == [170, 175, 180, 185]


def test_invalid_target_mode(grade_c):
    with pytest.raises(ValueError, match="Unknown C target mode"):
        transform_grade_c_target(grade_c, "unknown")


def test_grade_c_not_used_in_history(fold_train, grade_c):
    concert = pd.DataFrame([make_record("V1", "2024-01-10", "A", 220, sequence=3)])

    same_tour_c = grade_c.assign(artist="A", tour_name="T1")
    with_c = pd.concat([fold_train, same_tour_c], ignore_index=True)

    pd.testing.assert_frame_equal(
        build_features(concert, fold_train),
        build_features(concert, with_c),
    )


def test_confidence_grade_not_a_feature():
    assert "confidence_grade" not in CORE_FEATURES
    assert "sample_weight" not in CORE_FEATURES
