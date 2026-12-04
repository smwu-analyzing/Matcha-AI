import hashlib
from types import SimpleNamespace

import pytest

from matcha_ai.evaluation import tracking


def test_file_sha256(tmp_path):
    path = tmp_path / "sample.csv"
    path.write_bytes(b"test")

    expected = hashlib.sha256(b"test").hexdigest()

    assert tracking.file_sha256(path) == expected


def test_clean_metric_values():
    result = tracking.clean_metric_values(
        {
            "mae": 19.07,
            "n_pred": 27,
            "missing": None,
            "nan": float("nan"),
            "inf": float("inf"),
        }
    )

    assert result == {
        "mae": 19.07,
        "n_pred": 27.0,
    }


def test_run_key_is_reproducible():
    first = tracking.make_run_key(
        "baseline-3",
        {"a": 1, "b": 2},
        {"mae": 19.07},
    )

    second = tracking.make_run_key(
        "baseline-3",
        {"b": 2, "a": 1},
        {"mae": 19.07},
    )

    assert first == second


def test_run_key_changes_with_params():
    first = tracking.make_run_key(
        "ridge",
        {"alpha": 10},
        {"mae": 20},
    )

    second = tracking.make_run_key(
        "ridge",
        {"alpha": 50},
        {"mae": 20},
    )

    assert first != second


def test_run_key_changes_with_artifact(tmp_path):
    path = tmp_path / "metrics.csv"
    path.write_text("mae,20", encoding="utf-8")

    first = tracking.make_run_key(
        "ridge",
        {},
        {"mae": 20},
        artifact_paths=[path],
    )

    path.write_text("mae,19", encoding="utf-8")

    second = tracking.make_run_key(
        "ridge",
        {},
        {"mae": 20},
        artifact_paths=[path],
    )

    assert first != second


def test_finished_run_is_reused(monkeypatch):
    existing = SimpleNamespace(
        info=SimpleNamespace(
            status="FINISHED",
            run_id="existing-run",
        )
    )

    monkeypatch.setattr(
        tracking.mlflow,
        "get_tracking_uri",
        lambda: "azureml://test",
    )

    monkeypatch.setattr(
        tracking.mlflow,
        "active_run",
        lambda: None,
    )

    monkeypatch.setattr(
        tracking.mlflow,
        "search_runs",
        lambda **kwargs: [existing],
    )

    def fail_start_run(**kwargs):
        raise AssertionError("A duplicate run must not be created")

    monkeypatch.setattr(
        tracking.mlflow,
        "start_run",
        fail_start_run,
    )

    run_id = tracking.log_experiment(
        experiment_id="test",
        run_name="baseline-3",
        params={},
        metrics={"mae": 19.07},
    )

    assert run_id == "existing-run"


def _patch_tracking(monkeypatch, existing, started):
    monkeypatch.setattr(tracking.mlflow, "get_tracking_uri", lambda: "azureml://test")
    monkeypatch.setattr(tracking.mlflow, "active_run", lambda: None)
    monkeypatch.setattr(tracking.mlflow, "search_runs", lambda **kwargs: existing)

    class Run:
        def __enter__(self):
            started.append(True)
            return SimpleNamespace(info=SimpleNamespace(run_id="new-run"))

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(tracking.mlflow, "start_run", lambda **kwargs: Run())
    monkeypatch.setattr(tracking.mlflow, "log_params", lambda *args, **kwargs: None)
    monkeypatch.setattr(tracking.mlflow, "log_metrics", lambda *args, **kwargs: None)


def test_running_run_raises_with_run_id(monkeypatch):
    existing = [SimpleNamespace(info=SimpleNamespace(status="RUNNING", run_id="stuck-run"))]
    started = []

    _patch_tracking(monkeypatch, existing, started)

    with pytest.raises(RuntimeError, match="stuck-run"):
        tracking.log_experiment(
            experiment_id="test",
            run_name="baseline-3",
            params={},
            metrics={"mae": 19.07},
        )

    assert not started


def test_failed_run_creates_new_run(monkeypatch):
    existing = [SimpleNamespace(info=SimpleNamespace(status="FAILED", run_id="failed-run"))]
    started = []

    _patch_tracking(monkeypatch, existing, started)

    run_id = tracking.log_experiment(
        experiment_id="test",
        run_name="baseline-3",
        params={},
        metrics={"mae": 19.07},
    )

    assert run_id == "new-run"
    assert started == [True]
