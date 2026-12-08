import pytest


@pytest.fixture(autouse=True)
def _isolate_mlflow(tmp_path_factory, monkeypatch):
    """Keep MLflow runs from tests out of the working directory."""
    root = tmp_path_factory.mktemp("mlflow")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{root / 'mlflow.db'}")
    monkeypatch.setenv("MLFLOW_ARTIFACT_LOCATION", str(root / "artifacts"))
