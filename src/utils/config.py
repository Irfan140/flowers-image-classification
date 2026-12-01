"""Configuration loading helpers."""

import os
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and return its contents as a dictionary."""
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return data or {}


def _config_path(value: str, train_config_path: Path) -> Path:
    """Resolve a config reference from the project or train-config directory."""
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate
    project_candidate = train_config_path.parent.parent / candidate
    for path in (candidate, project_candidate, train_config_path.parent / candidate):
        if path.exists():
            return path
    return train_config_path.parent / candidate


def load_pipeline_config(path: str | Path) -> dict[str, Any]:
    """Load training, model, and data configuration into one dictionary."""
    train_path = Path(path).resolve()
    config = load_yaml(train_path)
    data_path = _config_path(config.get("data_config", "data.yaml"), train_path)
    model_path = _config_path(config.get("model_config", "model.yaml"), train_path)
    config["data"] = load_yaml(data_path)
    config["model"] = load_yaml(model_path)
    project_root = train_path.parent.parent
    dataset_id = str(config["data"].get("kaggle_dataset", ""))
    owner, _, slug = dataset_id.partition("/")

    for key in ("data_dir",):
        value = config["data"].get(key)
        if value:
            formatted_value = _format_kaggle_path(value, owner, slug)
            if not Path(formatted_value).is_absolute():
                formatted_value = str(project_root / formatted_value)
            config["data"][key] = formatted_value
    for key in ("output_dir", "checkpoint_dir"):
        value = config.get(key)
        if value and not Path(value).is_absolute():
            config[key] = str(project_root / value)
    tracking_uri = config.get("mlflow", {}).get("tracking_uri")
    if tracking_uri and "://" not in str(tracking_uri) and not str(tracking_uri).startswith("file:"):
        config["mlflow"]["tracking_uri"] = str(project_root / tracking_uri)
    best_params_path = config.get("tuning", {}).get("best_params_path")
    if best_params_path and not Path(best_params_path).is_absolute():
        config["tuning"]["best_params_path"] = str(project_root / best_params_path)

    if os.getenv("KAGGLE_KERNEL_RUN_TYPE") or os.getenv("KAGGLE_URL_BASE"):
        config["data"]["data_dir"] = _format_kaggle_path(
            config["data"].get("kaggle_data_dir", config["data"].get("data_dir")),
            owner,
            slug,
        )
        download_dir = config["data"].get("kaggle_download_dir")
        if download_dir:
            config["data"]["download_dir"] = _format_kaggle_path(
                download_dir, owner, slug
            )
        kaggle_output_dir = config["data"].get("kaggle_output_dir") or config.get(
            "kaggle_output_dir"
        )
        if kaggle_output_dir:
            config["output_dir"] = kaggle_output_dir
            checkpoint_name = Path(config.get("checkpoint_dir", "checkpoints")).name
            config["checkpoint_dir"] = str(
                Path(kaggle_output_dir) / checkpoint_name
            )

    return config


def _format_kaggle_path(value: str, owner: str, slug: str) -> str:
    """Substitute the dataset owner and slug in a configured Kaggle path."""
    return str(value).format(dataset_owner=owner, dataset_slug=slug)
