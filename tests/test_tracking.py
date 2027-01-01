import json

import mlflow
import pytest
from mlflow.tracking import MlflowClient
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier

from tracking import EXPERIMENT, log_run


@pytest.fixture(autouse=True)
def isolated_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)   # default artifact root is ./mlruns, keep it out of the repo
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")


@pytest.fixture
def model():
    X, y = make_classification(n_samples=200, n_features=5, random_state=0)
    return RandomForestClassifier(n_estimators=5, max_depth=3, random_state=0).fit(X, y)


def test_log_run_records_params_metrics_threshold_and_model(tmp_path, model):
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    (tmp_path / "threshold.json").write_text(json.dumps({"threshold": 0.521}))
    run_id = log_run("rf", model, {"roc_auc": 0.631, "recall": 0.33}, threshold=0.521,
                     extra_params={"split": "GroupShuffleSplit"}, tracking_uri=uri, artifact_dir=tmp_path)
    run = MlflowClient(uri).get_run(run_id)
    assert run.data.metrics["roc_auc"] == pytest.approx(0.631)
    assert run.data.metrics["decision_threshold"] == pytest.approx(0.521)
    assert run.data.params["max_depth"] == "3" and run.data.params["split"] == "GroupShuffleSplit"
    assert run.info.run_name == "rf"
    arts = [a.path for a in MlflowClient(uri).list_artifacts(run_id)]
    assert "threshold.json" in arts


def test_logged_model_can_be_loaded_back(tmp_path, model):
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    run_id = log_run("rf", model, {"roc_auc": 0.6}, tracking_uri=uri, artifact_dir=tmp_path)
    loaded = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
    X, _ = make_classification(n_samples=5, n_features=5, random_state=1)
    assert list(loaded.predict(X)) == list(model.predict(X))


def test_empty_metrics_are_rejected(tmp_path, model):
    with pytest.raises(ValueError):
        log_run("rf", model, {}, tracking_uri=f"sqlite:///{tmp_path}/mlflow.db")


def test_experiment_is_named(tmp_path, model):
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    log_run("rf", model, {"roc_auc": 0.6}, tracking_uri=uri, artifact_dir=tmp_path)
    assert MlflowClient(uri).get_experiment_by_name(EXPERIMENT) is not None
