"""Kaggle download and generic class-folder dataset discovery."""

from __future__ import annotations

import os
import subprocess
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch
from torch.utils.data import Dataset, random_split
from torchvision.datasets import ImageFolder

from .transforms import get_image_transform


IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".webp", ".tif", ".tiff"
}
SPLIT_NAMES = {
    "train": {"train", "training", "train_set", "training_set"},
    "validation": {"validation", "valid", "val", "validation_set", "val_set"},
    "test": {"test", "testing", "test_set", "testing_set"},
}


@dataclass(frozen=True)
class DatasetSplits:
    """Datasets and metadata needed to construct the classifier."""

    train: Dataset
    validation: Dataset
    test: Dataset
    class_names: tuple[str, ...]
    in_channels: int

    @property
    def num_classes(self) -> int:
        return len(self.class_names)


@dataclass(frozen=True)
class DatasetLayout:
    """Detected train, validation, and test folders."""

    root: Path
    train_dir: Path
    validation_dir: Path | None
    test_dir: Path | None
    unsplit: bool = False


def get_image_datasets(
    data_config: Mapping[str, Any],
    seed: int = 42,
) -> DatasetSplits:
    """Download a Kaggle dataset if needed and make train/val/test splits."""
    dataset_root = ensure_dataset_available(data_config)
    image_channels = int(data_config.get("image_channels", 3))
    image_size = data_config.get("image_size", 128)
    validation_split = float(data_config.get("validation_split", 0.1))
    test_split = float(data_config.get("test_split", 0.1))
    if image_channels not in {1, 3}:
        raise ValueError("image_channels must be 1 or 3")
    if not 0 < validation_split or not 0 < test_split or validation_split + test_split >= 1:
        raise ValueError("validation_split and test_split must be positive and sum to less than 1")

    transform = get_image_transform(
        image_size=image_size,
        image_channels=image_channels,
    )
    layout = _find_layout(dataset_root)
    if layout is None:
        raise ValueError(
            f"No labeled image folders found under {dataset_root}. "
            "Expected train/class_name/image.jpg and optional validation/test folders."
        )

    return _load_splits(
        layout=layout,
        transform=transform,
        validation_split=validation_split,
        test_split=test_split,
        image_channels=image_channels,
        seed=seed,
    )


def ensure_dataset_available(data_config: Mapping[str, Any]) -> Path:
    """Locate the configured dataset or download it from Kaggle."""
    dataset_id = str(data_config.get("kaggle_dataset", "")).strip()
    data_dir = Path(data_config.get("data_dir", "data/kaggle")).expanduser()
    download_dir_value = data_config.get("download_dir")
    download_dir = Path(download_dir_value).expanduser() if download_dir_value else None
    return _locate_dataset(
        data_dir=data_dir,
        download_dir=download_dir,
        dataset_id=dataset_id,
        auto_download=bool(data_config.get("auto_download", True)),
    )


def download_kaggle_dataset(
    dataset_id: str,
    destination: str | Path,
) -> Path:
    """Download and unzip a Kaggle dataset unless its marker is present."""
    if not dataset_id or "/" not in dataset_id or "YOUR_" in dataset_id.upper():
        raise ValueError(
            "Set data.kaggle_dataset to a Kaggle identifier such as owner/dataset-slug."
        )
    target = Path(destination).expanduser()
    target.mkdir(parents=True, exist_ok=True)
    marker = target / ".kaggle_dataset_id"
    if marker.exists() and marker.read_text(encoding="utf-8").strip() == dataset_id:
        return target

    _load_kaggle_secret()
    try:
        subprocess.run(
            [
                "kaggle",
                "datasets",
                "download",
                dataset_id,
                "--path",
                str(target),
                "--unzip",
            ],
            check=True,
        )
    except FileNotFoundError as error:
        raise RuntimeError(
            "Kaggle CLI is missing. Install requirements.txt and configure Kaggle API credentials."
        ) from error
    marker.write_text(dataset_id, encoding="utf-8")
    return target


def _load_kaggle_secret() -> None:
    """Read an optional Kaggle notebook secret for CLI downloads."""
    token = os.getenv("KAGGLE_API_TOKEN", "")
    if token.upper().startswith("YOUR_"):
        os.environ.pop("KAGGLE_API_TOKEN", None)
        token = ""
    for variable in ("KAGGLE_USERNAME", "KAGGLE_KEY"):
        if os.getenv(variable, "").upper().startswith("YOUR_"):
            os.environ.pop(variable, None)
    running_on_kaggle = bool(
        os.getenv("KAGGLE_KERNEL_RUN_TYPE") or os.getenv("KAGGLE_URL_BASE")
    )
    if token or not running_on_kaggle:
        return
    try:
        from kaggle_secrets import UserSecretsClient

        token = UserSecretsClient().get_secret("KAGGLE_API_TOKEN")
    except Exception:
        return
    if token:
        os.environ["KAGGLE_API_TOKEN"] = token


def _locate_dataset(
    data_dir: Path,
    download_dir: Path | None,
    dataset_id: str,
    auto_download: bool,
) -> Path:
    """Search configured mounts and caches before downloading the dataset."""
    slug = dataset_id.rsplit("/", 1)[-1]
    dataset_key = dataset_id.replace("/", "__")
    search_roots: list[Path] = []
    for base in (data_dir, download_dir):
        if base is None:
            continue
        search_roots.extend((base / slug, base / dataset_key, base))
    for root in _unique_paths(search_roots):
        if root.is_dir() and _find_layout(root) is not None:
            return root

    if not auto_download:
        raise FileNotFoundError(
            f"Dataset {dataset_id!r} was not found in the configured data directories."
        )
    destination = download_dir or data_dir
    downloaded_root = download_kaggle_dataset(dataset_id, destination)
    if _find_layout(downloaded_root) is None:
        raise ValueError(
            f"Downloaded {dataset_id!r}, but found no class-folder image dataset under "
            f"{downloaded_root}. Arrange labeled images as class subfolders or add a dataset adapter."
        )
    return downloaded_root


def _find_layout(root: Path, max_depth: int = 5) -> DatasetLayout | None:
    """Find a split-folder layout or a single class-folder root."""
    queue: deque[tuple[Path, int]] = deque([(root, 0)])
    unsplit_candidates: list[Path] = []
    while queue:
        current, depth = queue.popleft()
        if not current.is_dir():
            continue
        children = {
            child.name.lower(): child
            for child in current.iterdir()
            if child.is_dir() and not child.name.startswith(".")
        }
        split_dirs = {
            split: next(
                (children[name] for name in aliases if name in children),
                None,
            )
            for split, aliases in SPLIT_NAMES.items()
        }
        train_dir = split_dirs["train"]
        if train_dir is not None and _is_image_folder_root(train_dir):
            validation_dir = split_dirs["validation"]
            test_dir = split_dirs["test"]
            if validation_dir is not None and not _is_image_folder_root(validation_dir):
                validation_dir = None
            if test_dir is not None and not _is_image_folder_root(test_dir):
                test_dir = None
            return DatasetLayout(
                root=current,
                train_dir=train_dir,
                validation_dir=validation_dir,
                test_dir=test_dir,
            )
        if _is_image_folder_root(current):
            unsplit_candidates.append(current)
        if depth < max_depth:
            for child in sorted(children.values()):
                queue.append((child, depth + 1))
    if unsplit_candidates:
        return DatasetLayout(
            root=unsplit_candidates[0],
            train_dir=unsplit_candidates[0],
            validation_dir=None,
            test_dir=None,
            unsplit=True,
        )
    return None


def _is_image_folder_root(path: Path) -> bool:
    """Check that at least two class directories contain supported images."""
    if not path.is_dir():
        return False
    class_dirs = [
        child
        for child in path.iterdir()
        if child.is_dir() and not child.name.startswith(".")
    ]
    if len(class_dirs) < 2:
        return False
    return all(_contains_image(class_dir) for class_dir in class_dirs)


def _contains_image(directory: Path) -> bool:
    return any(
        path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        for path in directory.rglob("*")
    )


def _load_splits(
    layout: DatasetLayout,
    transform: Any,
    validation_split: float,
    test_split: float,
    image_channels: int,
    seed: int,
) -> DatasetSplits:
    """Load explicit splits or reserve deterministic subsets from train."""
    if layout.unsplit:
        full_dataset = ImageFolder(layout.train_dir, transform=transform)
        train_dataset, validation_dataset, test_dataset = _random_partitions(
            full_dataset,
            validation_split,
            test_split,
            seed,
        )
        classes = tuple(full_dataset.classes)
    else:
        full_train = ImageFolder(layout.train_dir, transform=transform)
        classes = tuple(full_train.classes)
        if layout.validation_dir is not None:
            validation_dataset = ImageFolder(layout.validation_dir, transform=transform)
            _check_class_names(classes, validation_dataset.classes, layout.validation_dir)
        else:
            validation_dataset = None
        if layout.test_dir is not None:
            test_dataset = ImageFolder(layout.test_dir, transform=transform)
            _check_class_names(classes, test_dataset.classes, layout.test_dir)
        else:
            test_dataset = None

        if validation_dataset is None and test_dataset is None:
            train_dataset, validation_dataset, test_dataset = _random_partitions(
                full_train,
                validation_split,
                test_split,
                seed,
            )
        elif validation_dataset is None:
            train_dataset, validation_dataset = _split_one(
                full_train, validation_split, seed
            )
        elif test_dataset is None:
            train_dataset, test_dataset = _split_one(full_train, test_split, seed)
        else:
            train_dataset = full_train

    if len(classes) < 2:
        raise ValueError("Image classification requires at least two class folders.")
    return DatasetSplits(
        train=train_dataset,
        validation=validation_dataset,
        test=test_dataset,
        class_names=classes,
        in_channels=image_channels,
    )


def _random_partitions(
    dataset: Dataset,
    validation_split: float,
    test_split: float,
    seed: int,
) -> tuple[Dataset, Dataset, Dataset]:
    count = len(dataset)
    validation_count = max(1, int(count * validation_split))
    test_count = max(1, int(count * test_split))
    train_count = count - validation_count - test_count
    if train_count < 1:
        raise ValueError("Dataset is too small for the configured train/validation/test splits.")
    return tuple(
        random_split(
            dataset,
            [train_count, validation_count, test_count],
            generator=torch.Generator().manual_seed(seed),
        )
    )  # type: ignore[return-value]


def _split_one(
    dataset: Dataset,
    split_fraction: float,
    seed: int,
) -> tuple[Dataset, Dataset]:
    split_count = max(1, int(len(dataset) * split_fraction))
    if len(dataset) - split_count < 1:
        raise ValueError("Dataset is too small for the requested split.")
    return tuple(
        random_split(
            dataset,
            [len(dataset) - split_count, split_count],
            generator=torch.Generator().manual_seed(seed),
        )
    )  # type: ignore[return-value]


def _check_class_names(
    expected: tuple[str, ...],
    actual: list[str],
    split_dir: Path,
) -> None:
    if tuple(actual) != expected:
        raise ValueError(
            f"Class folders in {split_dir} do not match the training folder. "
            f"Expected {expected}, found {tuple(actual)}."
        )


def _unique_paths(paths: list[Path]) -> list[Path]:
    seen: set[str] = set()
    unique: list[Path] = []
    for path in paths:
        key = os.path.normcase(str(path.resolve()))
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique
