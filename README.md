# Five-Flowers Image Classification

A modular PyTorch CNN project for classifying flower images. It downloads or reads the configured Kaggle dataset, tunes hyperparameters with Optuna, trains a model, saves checkpoints, and logs runs to local MLflow or DagsHub.

The current configuration uses the [5-Flowers Dataset](https://www.kaggle.com/datasets/irfan140/5-flowers), a cleaned copy published for reproducible training in the Training-pipeline project. Its original source is the [Flowers Dataset by imsparsh](https://www.kaggle.com/datasets/imsparsh/flowers-dataset). The dataset is licensed CC0-1.0 (public domain). Change the Kaggle ID in `configs/data.yaml` to use another compatible dataset.

## GPU and training modes

The pipeline uses one GPU per Optuna trial during tuning. After tuning, `train.py` automatically starts DDP across all visible GPUs when `distributed.enabled` and `distributed.use_all_gpus` are true.

| Command | GPU use | What it does |
| --- | --- | --- |
| `python train.py` | All visible GPUs by default | Runs DDP when multiple GPUs are available; otherwise uses one GPU or CPU |
| `python tune.py` | One GPU per concurrent trial | Runs the configured Optuna trials in parallel, then trains the best configuration using DDP across visible GPUs |
| `python train.py --no-ddp` | One GPU | Forces a regular single-process training run |

The default config runs 40 trials with ten epochs per trial. On a two-GPU Kaggle runtime, 20 trials run on each GPU, then the final 30-epoch run uses both GPUs. During final training, rank zero prints loss and validation metrics after every epoch; Optuna trial output is unchanged. The configured batch size is treated as the total batch across GPUs, so the tuned batch size is preserved for final training. Trial workers share an Optuna journal under `experiments/optuna.log`. Run `tune.py` directly; do not launch it with `torchrun`.

## The 5-Flowers dataset

The dataset contains JPG images in five classes:

- Daisy (`daisy`)
- Dandelion (`dandelion`)
- Rose (`rose`)
- Sunflower (`sunflower`)
- Tulip (`tulip`)

Each class has its own folder. The class-folder layout can be loaded directly with PyTorch `ImageFolder`, Keras `image_dataset_from_directory`, or this project's loader:

```text
flowers/
  daisy/*.jpg
  dandelion/*.jpg
  rose/*.jpg
  sunflower/*.jpg
  tulip/*.jpg
```

For a simple experiment, an 80/20 train/validation split and image sizes of 128×128 or 224×224 are good starting points. This project defaults to 128×128 and reserves separate 10% validation and 10% test holdouts for an unsplit dataset, giving an 80/10/10 split. Adjust `image_size`, `validation_split`, and `test_split` in `configs/data.yaml` as needed.

## Accepted dataset layouts

The loader also accepts explicit train, validation, and test folders:

```text
dataset/
  train/
    class_a/*.jpg
    class_b/*.jpg
  validation/       # optional, labeled class folders
    class_a/*.jpg
    class_b/*.jpg
  test/              # optional, labeled class folders
    class_a/*.jpg
    class_b/*.jpg
```

Recognized split names include `training`, `train_set`, `training_set`, `valid`, `val`, `validation_set`, `test_set`, and `testing`. If labeled validation or test folders are missing, the loader makes deterministic holdouts from labeled training images. Metrics then describe those held-out images, not any unlabeled test folder.

## Configuration and credentials

- `configs/data.yaml`: Kaggle dataset ID, data paths, image size, split fractions, and loader settings.
- `configs/model.yaml`: CNN channel widths and dropout.
- `configs/train.yaml`: epochs, optimizer, batch size, learning rate, checkpoint paths, MLflow, and Optuna ranges.

For local use, copy `.env.example` to `.env`. Keep real credentials in `.env` only; never commit them.

```powershell
Copy-Item .env.example .env
```

The pipeline downloads the dataset configured in `configs/data.yaml` when it cannot find the files locally. On Kaggle, keep internet enabled; you do not need to attach the dataset as a notebook input. If Kaggle requires API authentication, add a Kaggle API token as a notebook secret named `KAGGLE_API_TOKEN`; the downloader retrieves it automatically when needed. For local runs, set `KAGGLE_API_TOKEN` in `.env`.

For DagsHub, use the MLflow URL shown in the DagsHub repository's **Remote** settings:

```dotenv
MLFLOW_TRACKING_URI=https://dagshub.com/<DAGSHUB_USERNAME>/<DAGSHUB_REPO>.mlflow
MLFLOW_TRACKING_USERNAME=<DAGSHUB_USERNAME>
MLFLOW_TRACKING_PASSWORD=<DAGSHUB_ACCESS_TOKEN>
MLFLOW_EXPERIMENT_NAME=kaggle-image-cnn
```

The DagsHub token needs write access to the repository. In Kaggle, store it as a Kaggle Secret named `DAGSHUB_TOKEN`; the notebook retrieves it before training.

## Run on Kaggle

The notebook clones this GitHub repository, installs dependencies, configures DagsHub, then runs parallel Optuna trials followed by multi-GPU final training. Kaggle must be able to clone the GitHub repo; make it public or set up GitHub authentication separately. Select a two-GPU accelerator in the Kaggle notebook settings when available; the CLI metadata requests the T4 x2 machine shape.

### Option A: Kaggle CLI upload

1. Install the Kaggle CLI and authenticate it on your computer with `kaggle auth login` or `KAGGLE_API_TOKEN`.
2. Check `kaggle/kernel-metadata.json`. It enables GPU and internet but does not attach a dataset; the code downloads the dataset ID from `configs/data.yaml`. Update the Kaggle kernel `id` for your account if needed.
3. From the project root, run `./run_kaggle.py`. It uploads the notebook and starts it on Kaggle using the configured accelerator. Kaggle's `NvidiaTeslaT4` machine shape provides two T4 GPUs.

4. In the Kaggle notebook settings, attach `DAGSHUB_TOKEN` under **Add-ons → Secrets**. If the Kaggle CLI requires authentication to download the configured dataset, also add and attach `KAGGLE_API_TOKEN` with a token generated from your Kaggle account's API settings.

The CLI uses `kernel-metadata.json` for GPU and internet settings. Kaggle Secrets are configured in the website, not in the metadata file. If Windows Application Control blocks `kaggle.exe`, use Option B or ask your administrator to allow the CLI.

### Option B: Kaggle website import

1. Open the Kaggle Notebook editor and select **File → Import Notebook**.
2. Import `kaggle/kaggle_train.ipynb` from your computer.
3. In notebook settings, enable **GPU** and **Internet**. Importing the `.ipynb` does not apply the separate `kernel-metadata.json` settings.
4. Under **Add-ons → Secrets**, add and attach `DAGSHUB_TOKEN` with your DagsHub access token. If the Kaggle CLI requires authentication to download the configured dataset, also add and attach `KAGGLE_API_TOKEN` with a token generated from your Kaggle account's API settings.
5. Confirm the GitHub clone URL and DagsHub username/repository in the notebook match your accounts, then choose **Run All**.

The notebook's training cell runs the parallel tuning stage and then the final DDP training stage:

```python
!python training-pipeline/tune.py --config training-pipeline/configs/train.yaml
```

The next cell evaluates the best checkpoint on the labeled holdout split:

```python
!python training-pipeline/evaluate.py --config training-pipeline/configs/train.yaml --checkpoint /kaggle/working/outputs/checkpoints/best.pth
```

For a single fixed-parameter run, use this command instead:

```python
!python training-pipeline/train.py --config training-pipeline/configs/train.yaml
```

Kaggle writes checkpoints to `/kaggle/working/outputs/checkpoints`. The best checkpoint is also logged as an MLflow artifact. View remote runs in the DagsHub repository's **Experiments** tab or MLflow UI.

## Local commands

Run from the project root.

### Train once

```bash
python train.py --config configs/train.yaml
```

### Tune and train with the best parameters

```bash
python tune.py --config configs/train.yaml
```

The defaults are 40 trials, ten epochs per trial, and then a 30-epoch final run. With two GPUs, the trials are split between two independent workers and the final run uses both GPUs. Best parameters are saved to `experiments/best_params.json`. Add `--skip-final-training` to stop after tuning.

Tuning uses the shared Optuna journal at `experiments/optuna.log`. If a Kaggle session or coordinator stops, restart it with `python tune.py --config configs/train.yaml --resume` to continue the newest study with the configured `tuning.study_name` prefix. To resume a specific study, pass `--resume-study <full-study-name>`; the full name is printed when the study starts. Resume only after the previous coordinator and its workers have stopped, and keep the same search-space settings. A failed GPU worker is restarted up to `tuning.max_worker_restarts` times, and the remaining trials are redistributed to available GPUs. MLflow failures disable logging for that trial but do not stop training. `tuning.max_failed_trials` limits failed or pruned trials. If tuning ends with at least one completed trial, final training uses the best completed parameters; with no completed trials, it uses the base parameters in the config.

### DDP on two GPUs

```bash
torchrun --standalone --nproc_per_node=2 train.py --config configs/train.yaml
```

The equivalent helper is `bash scripts/run_distributed.sh --config configs/train.yaml`. DDP uses `DistributedSampler`; only rank 0 logs to MLflow and saves checkpoints. Since `distributed.use_all_gpus` is enabled by default, `python train.py` also launches DDP automatically when more than one GPU is visible. Pass `--no-ddp` to force one GPU.

To tune on multiple GPUs, then run final training with DDP on two GPUs:

```bash
python tune.py --config configs/train.yaml --skip-final-training && python train.py --config configs/train.yaml --params-file experiments/best_params.json
```

`tuning.parallel_trials`, `tuning.gpu_ids`, and `tuning.max_parallel_trials` control trial scheduling in `configs/train.yaml`. Set `parallel_trials: false` to run trials sequentially on one GPU. `data.num_workers` is set to one so two GPU processes do not oversubscribe Kaggle's CPU workers.

### Evaluate a checkpoint

```bash
python evaluate.py --config configs/train.yaml --checkpoint outputs/checkpoints/best.pth
```

Evaluation reports accuracy, precision, recall, F1, and loss.

## Checkpoints and MLflow

Checkpoints are saved under `outputs/checkpoints/`:

- `last.pth` after each epoch
- `best.pth` when the monitored validation metric improves
- `checkpoint_epoch_N.pth` every five epochs

Local MLflow metadata is in `experiments/mlflow.db`; artifacts are in `experiments/mlruns`. Set `MLFLOW_TRACKING_URI` to the DagsHub URL for future remote runs. The tracker logs parameters, per-epoch metrics, and the best checkpoint. Existing local runs stay local unless migrated or rerun against DagsHub.

## Optional local Docker run

```powershell
docker build -f Dockerfile.train -t training-pipeline .
$projectPath = (Get-Location).Path.Replace('\', '/')
docker run --rm --shm-size=1g --env-file .env `
  --mount "type=bind,source=$projectPath/data,target=/app/data" `
  --mount "type=bind,source=$projectPath/outputs,target=/app/outputs" `
  --mount "type=bind,source=$projectPath/experiments,target=/app/experiments" `
  training-pipeline
```

Omit `--gpus all` on a machine without Docker GPU support; `device: auto` falls back to CPU. The shared-memory setting supports the configured data-loader workers.
