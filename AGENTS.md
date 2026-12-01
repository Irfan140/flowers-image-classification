# Repository Guidelines

## Project Structure & Module Organization

This repository is a modular PyTorch image-classification project for the 5-Flowers dataset. Its five classes are Daisy, Dandelion, Rose, Sunflower, and Tulip. The configured dataset is the [cleaned Kaggle copy](https://www.kaggle.com/datasets/irfan140/5-flowers) published for reproducible training in the Training-pipeline project. Its original source is the [Flowers Dataset by imsparsh](https://www.kaggle.com/datasets/imsparsh/flowers-dataset), licensed CC0-1.0 (public domain).

Root entry points are `train.py`, `tune.py`, and `evaluate.py`. Keep implementation in `src/`: `data/` handles Kaggle datasets and loaders, `models/` defines the CNN, `training/` owns optimization and checkpoints, `evaluation/` calculates metrics, `tracking/` integrates MLflow, `tuning/` defines Optuna trials, and `utils/` contains configuration and device helpers. Edit hyperparameters and paths in `configs/`; Kaggle upload assets live in `kaggle/`. Runtime datasets, checkpoints, and MLflow data belong in `data/`, `outputs/`, and `experiments/` respectively, not in source control.

### Dataset conventions

- Keep the five class names and their lowercase folder names: `daisy`, `dandelion`, `rose`, `sunflower`, and `tulip`.
- The dataset is arranged as one class folder per flower, for example `flowers/daisy/*.jpg`; the loader uses `ImageFolder` and supports the Kaggle archive's enclosing directory.
- The configured Kaggle dataset ID is `irfan140/5-flowers`. Keep dataset IDs and image paths in `configs/data.yaml`, not in source modules.
- The configuration defaults to 128×128 images and deterministic 80/10/10 train/validation/test holdouts for an unsplit dataset. A simple 80/20 train/validation split is also suitable for examples; change both split fractions in config if using that setup.

## Build, Test, and Development Commands

- `uv sync` installs the project dependencies from `pyproject.toml` and `uv.lock`.
- `python train.py --config configs/train.yaml` runs training with configured settings.
- `python tune.py --config configs/train.yaml` runs Optuna tuning and then final training.
- `python evaluate.py --config configs/train.yaml --checkpoint outputs/checkpoints/best.pth` evaluates a saved checkpoint.
- `docker build -f Dockerfile.train -t training-pipeline .` builds the optional local image.
- `python -m compileall train.py tune.py evaluate.py src` checks Python syntax without starting training.

Run commands from the repository root. Adjust dataset paths and run settings in `configs/data.yaml`, `configs/model.yaml`, and `configs/train.yaml` rather than hard-coding them in modules.

## Coding Style & Naming Conventions

Use four spaces for Python indentation, `snake_case` for modules, functions, and variables, and `PascalCase` for classes. Keep each module focused on its existing responsibility and preserve the configurable paths and settings. No formatter or linter is currently configured; keep changes consistent with nearby code and use type annotations where they clarify interfaces.

## Testing Guidelines

No automated test suite is currently tracked. For code changes, run the compile command above and perform a focused manual check of the affected entry point or component. Do not use a full training run as a routine syntax check; it downloads data and consumes compute.

## Commit & Pull Request Guidelines

Recent history follows Conventional Commit prefixes, for example `feat: ...` and `fix: ...`. Use a short imperative summary, such as `fix: retry transient tracking failures`. Pull requests should explain the behavior changed, list validation performed, and call out config or dataset changes. Include relevant logs for training or tuning behavior changes.

## Security & Configuration Tips

Keep Kaggle and DagsHub credentials in an untracked `.env` file or Kaggle Secrets. Use `.env.example` only for placeholder values, and never commit tokens, downloaded datasets, checkpoints, or MLflow run data.
