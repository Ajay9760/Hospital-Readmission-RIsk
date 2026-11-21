"""Thin MLflow helper so every training run records params, metrics, threshold and the model.

Use it from the notebook after fitting a model:

    from tracking import log_run
    log_run("random_forest", rf, metrics={"roc_auc": 0.631, ...}, threshold=0.521,
            extra_params={"split": "GroupShuffleSplit(test_size=0.2, seed=42)"})

Runs are stored in ./mlflow.db (SQLite) by default. View them with:  mlflow ui --backend-store-uri sqlite:///mlflow.db
Pass the metrics you actually computed on the test set; this helper records, it does not compute.
"""
import json
from pathlib import Path

import mlflow
import mlflow.sklearn

EXPERIMENT = "hospital-readmission"
DEFAULT_URI = "sqlite:///mlflow.db"   # the file-store backend is in maintenance mode in current MLflow
# MLflow now saves sklearn models with skops, which refuses unknown types by default. Tree ensembles
# need this one type allowed. Only trust it for models you trained yourself, never for downloaded ones.
TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]
ARTIFACT_FILES = ("model_columns.json", "scaled_columns.json", "threshold.json")


def _simple(params: dict) -> dict:
    """MLflow params must be short scalars: keep only those."""
    return {k: v for k, v in params.items() if isinstance(v, (str, int, float, bool)) or v is None}


def log_run(run_name: str, model, metrics: dict, threshold: float | None = None,
            extra_params: dict | None = None, tracking_uri: str | None = None,
            artifact_dir: str | Path = ".") -> str:
    """Log one training run and return its MLflow run id."""
    if not metrics:
        raise ValueError("metrics must not be empty: log the numbers you measured")
    mlflow.set_tracking_uri(tracking_uri or DEFAULT_URI)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name) as run:
        params = _simple(model.get_params()) if hasattr(model, "get_params") else {}
        params.update(extra_params or {})
        mlflow.log_params(params)
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        if threshold is not None:
            mlflow.log_metric("decision_threshold", float(threshold))
        mlflow.sklearn.log_model(model, name="model", skops_trusted_types=TRUSTED_TYPES)
        for fname in ARTIFACT_FILES:
            path = Path(artifact_dir) / fname
            if path.exists():
                mlflow.log_artifact(str(path))
        return run.info.run_id
