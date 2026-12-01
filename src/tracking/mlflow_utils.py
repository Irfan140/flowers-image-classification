"""MLflow tracking with a local SQLite fallback."""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import unquote, urlsplit


DEFAULT_TRACKING_URI = "./experiments/mlruns"
_WARNED_TRACKING_FAILURE = False


def load_environment(env_file: str | Path = ".env") -> None:
    """Load local environment values when python-dotenv is installed."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(dotenv_path=env_file, override=False)


def _resolve_tracking_config(config_uri: str | None = None) -> tuple[str, str | None]:
    """Use SQLite metadata and a local artifact folder for local tracking."""
    uri = os.getenv("MLFLOW_TRACKING_URI") or config_uri or DEFAULT_TRACKING_URI
    if uri.startswith("sqlite:") or uri.startswith(("http://", "https://", "databricks://")):
        return uri, None

    if uri.startswith("file:"):
        path_value = unquote(urlsplit(uri).path)
        if os.name == "nt" and len(path_value) > 2 and path_value[0] == "/" and path_value[2] == ":":
            path_value = path_value[1:]
        artifacts_dir = Path(path_value).expanduser().resolve()
    elif "://" not in uri:
        artifacts_dir = Path(uri).expanduser().resolve()
    else:
        return uri, None

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    database_path = artifacts_dir.parent / "mlflow.db"
    database_path.parent.mkdir(parents=True, exist_ok=True)
    tracking_uri = f"sqlite:///{database_path.as_posix()}?timeout=60"
    return tracking_uri, artifacts_dir.as_uri()


def get_tracking_uri(config_uri: str | None = None) -> str:
    """Choose the environment URI before config and local default."""
    return _resolve_tracking_config(config_uri)[0]


class MLflowTracker:
    """No-op-safe wrapper around one MLflow run."""

    def __init__(
        self,
        enabled: bool = True,
        tracking_uri: str | None = None,
        experiment_name: str = "kaggle-image-cnn",
        run_name: str | None = None,
    ) -> None:
        self.enabled = enabled
        self.run_name = run_name
        self.tracking_uri, self.artifact_location = _resolve_tracking_config(tracking_uri)
        self._mlflow: Any | None = None
        self._active = False
        if enabled:
            self._configure(experiment_name)

    def _configure(self, experiment_name: str) -> None:
        try:
            import mlflow
        except ImportError:
            warnings.warn("MLflow is not installed; tracking is disabled.", stacklevel=2)
            self.enabled = False
            return
        self._mlflow = mlflow
        try:
            mlflow.set_tracking_uri(self.tracking_uri)
            selected_experiment = os.getenv("MLFLOW_EXPERIMENT_NAME") or experiment_name
            if self.artifact_location:
                client = mlflow.tracking.MlflowClient()
                if client.get_experiment_by_name(selected_experiment) is None:
                    try:
                        client.create_experiment(
                            name=selected_experiment,
                            artifact_location=self.artifact_location,
                        )
                    except mlflow.exceptions.MlflowException:
                        if client.get_experiment_by_name(selected_experiment) is None:
                            raise
            mlflow.set_experiment(selected_experiment)
        except Exception as error:
            self._disable_tracking("configure", error)

    def _disable_tracking(self, operation: str, error: Exception) -> None:
        """Disable tracking for this run after a tracking service failure."""
        global _WARNED_TRACKING_FAILURE
        if not _WARNED_TRACKING_FAILURE:
            warnings.warn(
                f"MLflow {operation} failed; continuing without tracking for this run: "
                f"{type(error).__name__}: {error}",
                stacklevel=2,
            )
            _WARNED_TRACKING_FAILURE = True
        was_active = self._active
        self.enabled = False
        self._active = False
        if was_active and self._mlflow is not None:
            try:
                self._mlflow.end_run()
            except Exception:
                pass

    def start_run(self) -> None:
        """Start a run if tracking is enabled."""
        if self.enabled and self._mlflow is not None and not self._active:
            try:
                self._mlflow.start_run(run_name=self.run_name)
                self._active = True
            except Exception as error:
                self._disable_tracking("start_run", error)

    def end_run(self) -> None:
        """Close the active MLflow run."""
        if self.enabled and self._mlflow is not None and self._active:
            try:
                self._mlflow.end_run()
                self._active = False
            except Exception as error:
                self._disable_tracking("end_run", error)

    def log_params(self, params: Mapping[str, Any]) -> None:
        """Log primitive hyperparameters."""
        if self.enabled and self._mlflow is not None:
            try:
                self._mlflow.log_params(_serializable_mapping(params))
            except Exception as error:
                self._disable_tracking("log_params", error)

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        """Log scalar metrics for one epoch."""
        if self.enabled and self._mlflow is not None:
            cleaned = {name: float(value) for name, value in metrics.items()}
            try:
                self._mlflow.log_metrics(cleaned, step=step)
            except Exception as error:
                self._disable_tracking("log_metrics", error)

    def log_artifact(self, path: str | Path, artifact_path: str | None = None) -> None:
        """Log a saved checkpoint as an MLflow artifact."""
        if self.enabled and self._mlflow is not None:
            try:
                self._mlflow.log_artifact(str(path), artifact_path=artifact_path)
            except Exception as error:
                self._disable_tracking("log_artifact", error)

    def __enter__(self) -> "MLflowTracker":
        self.start_run()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.end_run()


def _serializable_mapping(values: Mapping[str, Any]) -> dict[str, str | int | float | bool]:
    result: dict[str, str | int | float | bool] = {}
    for key, value in values.items():
        if isinstance(value, (str, int, float, bool)):
            result[str(key)] = value
        elif value is not None:
            result[str(key)] = str(value)
    return result
