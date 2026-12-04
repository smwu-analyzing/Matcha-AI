import numpy as np
import pandas as pd
import pytest

from matcha_ai.evaluation.quantiles import (
    apply_quantile_offsets,
    evaluate_quantiles,
    expanding_fold_quantiles,
    fit_residual_offsets,
    pinball_loss,
)


def test_offsets_keep_order():
    intervals = apply_quantile_offsets(pd.Series([200.0, 210.0]), {0.8: -5.0, 0.9: -10.0})

    assert (intervals["p80"] >= intervals["p50"]).all()
    assert (intervals["p90"] >= intervals["p80"]).all()


def test_fit_residual_offsets():
    offsets = fit_residual_offsets(np.arange(0, 11))

    assert offsets[0.8] == pytest.approx(8)
    assert offsets[0.9] == pytest.approx(9)


def test_fit_residual_offsets_empty():
    with pytest.raises(ValueError, match="Residuals"):
        fit_residual_offsets([])


def test_expanding_quantiles_use_only_previous_folds():
    oof = pd.DataFrame(
        {
            "fold": [1, 1, 2, 2, 3],
            "actual": [210.0, 220.0, 200.0, 200.0, 200.0],
            "pred": [200.0, 200.0, 200.0, 200.0, 200.0],
        }
    )

    intervals = expanding_fold_quantiles(oof, "pred", "actual")

    assert list(intervals.index) == [2, 3, 4]

    changed = oof.copy()
    changed.loc[[2, 3, 4], "actual"] = 999

    pd.testing.assert_frame_equal(
        intervals.loc[[2, 3]],
        expanding_fold_quantiles(changed, "pred", "actual").loc[[2, 3]],
    )


def test_pinball_loss():
    assert pinball_loss([210.0], [200.0], 0.9) == pytest.approx(9.0)
    assert pinball_loss([190.0], [200.0], 0.9) == pytest.approx(1.0)


def test_evaluate_quantiles():
    intervals = pd.DataFrame({"p50": [200.0, 200.0], "p80": [210.0, 210.0], "p90": [220.0, 220.0]})

    scores = evaluate_quantiles(pd.Series([205.0, 230.0]), intervals)

    assert scores["p90_coverage_pct"] == 50
    assert scores["p90_width_mean"] == 20
    assert scores["p90_excess_mean"] == 10
    assert scores["order_violations"] == 0
