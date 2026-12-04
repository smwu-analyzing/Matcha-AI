import hashlib
import json
import math
import os
import subprocess
from pathlib import Path

import mlflow
from dotenv import dotenv_values

RESULT_PATHS = ["src", "tests", "data", "pyproject.toml", "uv.lock"]


def configure_tracking(root):
    config = dotenv_values(Path(root) / ".env.mlflow")

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI") or config.get("MLFLOW_TRACKING_URI")

    experiment_name = (
        os.getenv("MLFLOW_EXPERIMENT_NAME")
        or config.get("MLFLOW_EXPERIMENT_NAME")
        or "matcha-concert-prediction"
    )

    if not tracking_uri:
        raise ValueError("MLFLOW_TRACKING_URI is missing")

    if not tracking_uri.startswith("azureml://"):
        raise ValueError("Azure ML tracking URI is required")

    mlflow.set_tracking_uri(tracking_uri)

    return mlflow.set_experiment(experiment_name)


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def get_experiment_metadata(root, data_path):
    root = Path(root)

    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        text=True,
    ).strip()

    status = subprocess.check_output(
        ["git", "status", "--porcelain", "--", *RESULT_PATHS],
        cwd=root,
        text=True,
    ).strip()

    return {
        "git_commit": commit,
        "git_dirty": bool(status),
        "data_sha256": file_sha256(data_path),
        "uv_lock_sha256": file_sha256(root / "uv.lock"),
    }


def clean_metric_values(metrics):
    cleaned = {}

    for name, value in metrics.items():
        if value is None:
            continue

        number = float(value)

        if math.isfinite(number):
            cleaned[name] = number

    return cleaned


def make_run_key(
    run_name,
    params,
    metrics,
    tags=None,
    artifact_paths=(),
):
    payload = {
        "run_name": run_name,
        "params": params,
        "metrics": clean_metric_values(metrics),
        "tags": tags or {},
        "artifacts": {Path(path).name: file_sha256(path) for path in artifact_paths},
    }

    encoded = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def log_experiment(
    experiment_id,
    run_name,
    params,
    metrics,
    tags=None,
    artifact_paths=(),
):
    if not mlflow.get_tracking_uri().startswith("azureml://"):
        raise RuntimeError("Azure ML tracking is not configured")

    if mlflow.active_run() is not None:
        raise RuntimeError("Another MLflow run is already active")

    paths = [Path(path) for path in artifact_paths]

    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    if len({path.name for path in paths}) != len(paths):
        raise ValueError("Duplicate artifact filenames")

    clean_metrics = clean_metric_values(metrics)

    run_key = make_run_key(
        run_name,
        params,
        clean_metrics,
        tags,
        paths,
    )

    existing = mlflow.search_runs(
        experiment_ids=[experiment_id],
        filter_string=(f"tags.matcha_run_key = '{run_key}'"),
        output_format="list",
    )

    for previous in existing:
        if previous.info.status == "FINISHED":
            print(f"Reusing: {run_name}")
            return previous.info.run_id

    unfinished = [
        previous.info.run_id
        for previous in existing
        if previous.info.status in ["RUNNING", "SCHEDULED"]
    ]

    if unfinished:
        raise RuntimeError(
            f"An unfinished run exists: {run_name} (run_id={', '.join(unfinished)}). "
            "If it was interrupted, end it with "
            "MlflowClient().set_terminated(run_id, 'FAILED') and run again."
        )

    run_tags = {
        **(tags or {}),
        "matcha_run_key": run_key,
    }

    with mlflow.start_run(
        experiment_id=experiment_id,
        run_name=run_name,
        tags=run_tags,
    ) as run:
        mlflow.log_params(
            params,
            synchronous=True,
        )

        if clean_metrics:
            mlflow.log_metrics(
                clean_metrics,
                synchronous=True,
            )

        for path in paths:
            mlflow.log_artifact(
                str(path),
                artifact_path="evaluation",
            )

        run_id = run.info.run_id

    return run_id
