"""Tune hyperparameters across GPUs, then train the final model."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import optuna
import torch
from optuna.samplers import TPESampler
from optuna.storages.journal import JournalFileBackend

from src.data.dataset import ensure_dataset_available
from src.tracking.mlflow_utils import MLflowTracker, load_environment
from src.tuning.objective import objective
from src.utils.config import load_pipeline_config


def _create_storage(journal_path: Path) -> optuna.storages.JournalStorage:
    """Create shared journal storage for parallel trial workers."""
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    return optuna.storages.JournalStorage(JournalFileBackend(str(journal_path)))


def _trial_counts(study: optuna.Study) -> tuple[int, int]:
    """Count completed and unsuccessful trials in a study."""
    trials = study.get_trials(deepcopy=False)
    completed = sum(
        trial.state == optuna.trial.TrialState.COMPLETE for trial in trials
    )
    unsuccessful = sum(
        trial.state in {
            optuna.trial.TrialState.FAIL,
            optuna.trial.TrialState.PRUNED,
        }
        for trial in trials
    )
    return completed, unsuccessful


def _failure_limit_reached(unsuccessful: int, limit: int) -> bool:
    """Check the retry limit without stopping before the first CPU/GPU trial."""
    return unsuccessful > 0 and unsuccessful >= limit


def _fail_interrupted_trials(study: optuna.Study) -> int:
    """Mark trials left running after all worker processes have stopped."""
    interrupted = [
        trial.number
        for trial in study.get_trials(deepcopy=False)
        if trial.state == optuna.trial.TrialState.RUNNING
    ]
    for trial_number in interrupted:
        study.tell(trial_number, state=optuna.trial.TrialState.FAIL)
    return len(interrupted)


def _find_resume_study(
    storage: optuna.storages.JournalStorage,
    study_prefix: str,
    study_name: str | None = None,
) -> str:
    """Find a requested study or the newest study matching the configured prefix."""
    summaries = optuna.study.get_all_study_summaries(storage=storage)
    if study_name:
        if not any(summary.study_name == study_name for summary in summaries):
            raise ValueError(
                f"Optuna study {study_name!r} was not found in the shared journal."
            )
        return study_name

    matches = [
        summary
        for summary in summaries
        if summary.study_name == study_prefix
        or summary.study_name.startswith(f"{study_prefix}-")
    ]
    if not matches:
        raise ValueError(
            f"No Optuna study matching {study_prefix!r} was found in the journal."
        )
    matches.sort(
        key=lambda summary: summary.datetime_start.timestamp()
        if summary.datetime_start is not None
        else 0,
        reverse=True,
    )
    return matches[0].study_name


def _select_gpu_tokens(tuning_config: dict[str, Any]) -> list[str]:
    """Return physical GPU identifiers visible to this process."""
    if not torch.cuda.is_available():
        return []

    gpu_count = torch.cuda.device_count()
    visible_tokens = os.getenv("CUDA_VISIBLE_DEVICES", "").strip()
    if visible_tokens and visible_tokens != "-1":
        tokens = [token.strip() for token in visible_tokens.split(",") if token.strip()]
    else:
        tokens = [str(index) for index in range(gpu_count)]
    tokens = tokens[:gpu_count]

    configured_ids = tuning_config.get("gpu_ids", "auto")
    if isinstance(configured_ids, str) and configured_ids.lower() == "auto":
        selected = list(range(gpu_count))
    elif isinstance(configured_ids, list):
        selected = [int(value) for value in configured_ids]
        invalid = [value for value in selected if value < 0 or value >= gpu_count]
        if invalid:
            raise ValueError(
                f"Configured tuning GPU IDs {invalid} are not visible; "
                f"this process sees {gpu_count} GPU(s)."
            )
    else:
        raise ValueError("tuning.gpu_ids must be 'auto' or a list of visible GPU IDs.")

    max_workers = tuning_config.get("max_parallel_trials")
    if max_workers is not None:
        max_workers = int(max_workers)
        if max_workers < 1:
            raise ValueError("tuning.max_parallel_trials must be at least 1 or null.")
        selected = selected[:max_workers]

    return [tokens[index] for index in selected]


def _worker_command(
    config_path: Path,
    journal_path: Path,
    study_name: str,
    worker_trials: int,
    sampler_seed: int,
    target_completed_trials: int,
    max_failed_trials: int,
) -> list[str]:
    """Build the internal worker process command."""
    return [
        sys.executable,
        str(Path(__file__).resolve()),
        "--config",
        str(config_path),
        "--worker",
        "--journal-path",
        str(journal_path),
        "--study-name",
        study_name,
        "--worker-trials",
        str(worker_trials),
        "--sampler-seed",
        str(sampler_seed),
        "--target-completed-trials",
        str(target_completed_trials),
        "--max-failed-trials",
        str(max_failed_trials),
    ]


def _run_worker(
    config: dict[str, Any],
    journal_path: Path,
    study_name: str,
    n_trials: int,
    sampler_seed: int,
    target_completed_trials: int,
    max_failed_trials: int,
) -> None:
    """Run a set of trials in one GPU-isolated process."""
    assigned_gpu = os.getenv("TUNING_GPU_ID")
    if assigned_gpu:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError(f"Tuning worker could not isolate GPU {assigned_gpu}.")
        torch.cuda.set_device(0)
    study = optuna.load_study(
        study_name=study_name,
        storage=_create_storage(journal_path),
        sampler=TPESampler(seed=sampler_seed),
    )

    completed, unsuccessful = _trial_counts(study)
    if completed >= target_completed_trials or _failure_limit_reached(
        unsuccessful, max_failed_trials
    ):
        return

    def stop_at_trial_limit(
        current_study: optuna.Study,
        _: optuna.trial.FrozenTrial,
    ) -> None:
        completed, unsuccessful = _trial_counts(current_study)
        if completed >= target_completed_trials or _failure_limit_reached(
            unsuccessful, max_failed_trials
        ):
            current_study.stop()

    study.optimize(
        lambda trial: objective(trial, config),
        n_trials=n_trials,
        timeout=config.get("tuning", {}).get("timeout_seconds"),
        gc_after_trial=True,
        catch=(Exception,),
        callbacks=[stop_at_trial_limit],
    )


def _launch_gpu_workers(
    config_path: Path,
    journal_path: Path,
    study_name: str,
    gpu_tokens: list[str],
    n_trials: int,
    seed: int,
    max_worker_restarts: int,
    max_failed_trials: int,
) -> optuna.Study:
    """Run trial workers and restart failed GPUs while other workers continue."""
    active_gpus = list(gpu_tokens[: min(len(gpu_tokens), n_trials)])
    restart_counts = {gpu: 0 for gpu in active_gpus}
    storage = _create_storage(journal_path)
    study = optuna.load_study(study_name=study_name, storage=storage)
    completed, unsuccessful = _trial_counts(study)
    if completed >= n_trials or _failure_limit_reached(
        unsuccessful, max_failed_trials
    ):
        return study

    workers: dict[str, tuple[subprocess.Popen[bytes], int, int]] = {}

    def launch_worker(gpu_token: str, attempts: int) -> bool:
        """Start one isolated worker and remember its progress baseline."""
        completed, unsuccessful = _trial_counts(study)
        worker_index = gpu_tokens.index(gpu_token)
        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = gpu_token
        environment["TUNING_GPU_ID"] = gpu_token
        command = _worker_command(
            config_path=config_path,
            journal_path=journal_path,
            study_name=study_name,
            worker_trials=attempts,
            sampler_seed=seed + worker_index + completed,
            target_completed_trials=n_trials,
            max_failed_trials=max_failed_trials,
        )
        print(
            f"Starting tuning worker on GPU {gpu_token} "
            f"for up to {attempts} trial(s).",
            flush=True,
        )
        try:
            process = subprocess.Popen(
                command,
                cwd=config_path.parent.parent,
                env=environment,
            )
        except Exception as error:
            restart_counts[gpu_token] += 1
            print(f"Could not start worker on GPU {gpu_token}: {error}", flush=True)
            if restart_counts[gpu_token] > max_worker_restarts:
                active_gpus.remove(gpu_token)
                print(f"Retiring GPU {gpu_token} after repeated launch failures.", flush=True)
            return False
        workers[gpu_token] = (process, completed, unsuccessful)
        return True

    completed, _ = _trial_counts(study)
    initial_worker_count = min(len(active_gpus), max(1, n_trials - completed))
    remaining = max(1, n_trials - completed)
    base_trials, extra_trials = divmod(remaining, initial_worker_count)
    for worker_index, gpu_token in enumerate(active_gpus[:initial_worker_count]):
        attempts = base_trials + (1 if worker_index < extra_trials else 0)
        launch_worker(gpu_token, attempts)

    while True:
        study = optuna.load_study(study_name=study_name, storage=storage)
        completed, unsuccessful = _trial_counts(study)
        target_reached = completed >= n_trials
        failure_limit_reached = _failure_limit_reached(
            unsuccessful, max_failed_trials
        )

        if not target_reached and not failure_limit_reached:
            remaining = max(1, n_trials - completed)
            for gpu_token in list(active_gpus):
                if gpu_token not in workers:
                    launch_worker(gpu_token, remaining)

        if not workers:
            if target_reached or failure_limit_reached or not active_gpus:
                if failure_limit_reached and not target_reached:
                    print(
                        f"Reached the limit of {max_failed_trials} failed or pruned "
                        f"trial(s); continuing with {completed} completed trial(s).",
                        flush=True,
                    )
                elif not active_gpus and not target_reached:
                    print(
                        "No tuning GPU workers remain; using the best completed trial.",
                        flush=True,
                    )
                break
            time.sleep(0.5)
            continue

        time.sleep(0.5)
        for gpu_token, (process, progress_at_start, failures_at_start) in list(
            workers.items()
        ):
            return_code = process.poll()
            if return_code is None:
                continue
            del workers[gpu_token]
            study = optuna.load_study(study_name=study_name, storage=storage)
            completed_now, unsuccessful_now = _trial_counts(study)
            print(
                f"GPU {gpu_token} worker stopped; study has {completed_now}/{n_trials} "
                f"completed trial(s) and {unsuccessful_now} failed or pruned.",
                flush=True,
            )
            if completed_now >= n_trials or _failure_limit_reached(
                unsuccessful_now, max_failed_trials
            ):
                continue

            if return_code != 0:
                restart_counts[gpu_token] += 1
                if restart_counts[gpu_token] > max_worker_restarts:
                    active_gpus.remove(gpu_token)
                    print(
                        f"Worker on GPU {gpu_token} exited with code {return_code}; "
                        f"retiring it after {max_worker_restarts} restart(s).",
                        flush=True,
                    )
                    continue
                print(
                    f"Worker on GPU {gpu_token} exited with code {return_code}; "
                    f"restarting it ({restart_counts[gpu_token]}/{max_worker_restarts}) "
                    "while other workers continue.",
                    flush=True,
                )
            elif (
                completed_now == progress_at_start
                and unsuccessful_now == failures_at_start
            ):
                active_gpus.remove(gpu_token)
                print(
                    f"Worker on GPU {gpu_token} stopped without progress; "
                    "retiring it for this run.",
                    flush=True,
                )
                continue
            else:
                print(
                    f"Worker on GPU {gpu_token} finished its trial quota; "
                    "redistributing the remaining trials.",
                    flush=True,
                )

            attempts = max(1, n_trials - completed_now)
            launch_worker(gpu_token, attempts)

    return study


def _run_cpu_trials(
    study: optuna.Study,
    config: dict[str, Any],
    n_trials: int,
    max_failed_trials: int,
) -> optuna.Study:
    """Run remaining trials on CPU without letting one trial exception abort tuning."""
    timeout = config.get("tuning", {}).get("timeout_seconds")
    while True:
        completed, unsuccessful = _trial_counts(study)
        remaining = n_trials - completed
        if remaining <= 0 or _failure_limit_reached(unsuccessful, max_failed_trials):
            break
        prior_count = len(study.get_trials(deepcopy=False))

        def stop_at_trial_limit(
            current_study: optuna.Study,
            _: optuna.trial.FrozenTrial,
        ) -> None:
            completed_now, unsuccessful_now = _trial_counts(current_study)
            if completed_now >= n_trials or _failure_limit_reached(
                unsuccessful_now, max_failed_trials
            ):
                current_study.stop()

        study.optimize(
            lambda trial: objective(trial, config),
            n_trials=remaining,
            timeout=timeout,
            gc_after_trial=True,
            catch=(Exception,),
            callbacks=[stop_at_trial_limit],
        )
        completed_after, unsuccessful_after = _trial_counts(study)
        if (
            completed_after == completed
            and unsuccessful_after == unsuccessful
            and len(study.get_trials(deepcopy=False)) == prior_count
        ):
            print("CPU tuning made no progress before its timeout; stopping retries.", flush=True)
            break
    return study


def _run_final_training(
    config_path: Path,
    best_params_path: Path | None,
) -> None:
    """Run the final training entry point, which enables DDP from config."""
    command = [
        sys.executable,
        str(config_path.parent.parent / "train.py"),
        "--config",
        str(config_path),
    ]
    if best_params_path is not None:
        command.extend(["--params-file", str(best_params_path)])
    subprocess.run(command, cwd=config_path.parent.parent, check=True)


def _run_coordinator(args: argparse.Namespace) -> None:
    """Coordinate trial workers and optionally launch final training."""
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise RuntimeError(
            "Run tune.py directly. It assigns one GPU to each Optuna worker; "
            "do not launch tune.py with torchrun."
        )

    config_path = Path(args.config).resolve()
    config = load_pipeline_config(config_path)
    tuning_config = dict(config.get("tuning", {}))
    if args.resume and args.resume_study:
        raise ValueError("Use either --resume or --resume-study, not both.")
    dataset_root = ensure_dataset_available(config["data"])
    print(f"Dataset ready at {dataset_root}.", flush=True)
    tracker_config = dict(config.get("mlflow", {}))
    MLflowTracker(
        enabled=bool(tracker_config.get("enabled", True)),
        tracking_uri=tracker_config.get("tracking_uri"),
        experiment_name=(
            f"{tracker_config.get('experiment_name', 'kaggle-image-cnn')}-tuning"
        ),
    )
    n_trials = int(tuning_config.get("n_trials", 40))
    if n_trials < 1:
        raise ValueError("tuning.n_trials must be at least 1.")
    max_worker_restarts = int(tuning_config.get("max_worker_restarts", 3))
    max_failed_trials = int(tuning_config.get("max_failed_trials", 10))
    if max_worker_restarts < 0:
        raise ValueError("tuning.max_worker_restarts cannot be negative.")
    if max_failed_trials < 0:
        raise ValueError("tuning.max_failed_trials cannot be negative.")

    project_root = config_path.parent.parent
    journal_path = Path(tuning_config.get("journal_path", "experiments/optuna.log"))
    if not journal_path.is_absolute():
        journal_path = project_root / journal_path
    journal_path.parent.mkdir(parents=True, exist_ok=True)

    seed = int(config.get("seed", 42))
    sampler = TPESampler(seed=seed)
    storage = _create_storage(journal_path)
    study_prefix = str(tuning_config.get("study_name", "image-cnn-tuning"))
    if args.resume_study:
        study_name = _find_resume_study(
            storage,
            study_prefix=study_prefix,
            study_name=args.resume_study,
        )
    elif args.resume:
        study_name = _find_resume_study(storage, study_prefix=study_prefix)
    else:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        study_name = f"{study_prefix}-{run_id}-{uuid.uuid4().hex[:6]}"
        optuna.create_study(
            study_name=study_name,
            storage=storage,
            sampler=sampler,
            direction="maximize",
        )

    study = optuna.load_study(
        study_name=study_name,
        storage=storage,
        sampler=sampler,
    )
    if args.resume or args.resume_study:
        interrupted = _fail_interrupted_trials(study)
        if interrupted:
            print(
                f"Marked {interrupted} interrupted trial(s) as failed before resuming.",
                flush=True,
            )
    completed_before, _ = _trial_counts(study)
    print(
        f"Optuna study: {study_name} "
        f"({completed_before}/{n_trials} completed; journal: {journal_path}).",
        flush=True,
    )

    gpu_tokens = _select_gpu_tokens(tuning_config)
    if not bool(tuning_config.get("parallel_trials", True)):
        gpu_tokens = gpu_tokens[:1]

    if gpu_tokens:
        study = _launch_gpu_workers(
            config_path=config_path,
            journal_path=journal_path,
            study_name=study_name,
            gpu_tokens=gpu_tokens,
            n_trials=n_trials,
            seed=seed,
            max_worker_restarts=max_worker_restarts,
            max_failed_trials=max_failed_trials,
        )
    else:
        print("No CUDA GPU is available; running Optuna trials sequentially on CPU.")
        study = _run_cpu_trials(
            study=study,
            config=config,
            n_trials=n_trials,
            max_failed_trials=max_failed_trials,
        )

    study = optuna.load_study(study_name=study_name, storage=storage)
    completed_trials = [
        trial
        for trial in study.get_trials(deepcopy=False)
        if trial.state == optuna.trial.TrialState.COMPLETE
    ]
    unsuccessful = sum(
        trial.state in {
            optuna.trial.TrialState.FAIL,
            optuna.trial.TrialState.PRUNED,
        }
        for trial in study.get_trials(deepcopy=False)
    )
    best_params_path: Path | None = None
    best_params: dict[str, Any] | None = None
    if completed_trials:
        best_params = dict(study.best_params)
        best_params_path = Path(
            tuning_config.get("best_params_path", "experiments/best_params.json")
        )
        if not best_params_path.is_absolute():
            best_params_path = project_root / best_params_path
        best_params_path.parent.mkdir(parents=True, exist_ok=True)
        with best_params_path.open("w", encoding="utf-8") as handle:
            json.dump(best_params, handle, indent=2)
    else:
        print(
            "No trial completed successfully; final training will use the base "
            "parameters from configs/train.yaml and configs/model.yaml.",
            flush=True,
        )

    print(
        json.dumps(
            {
                "study_name": study_name,
                "worker_count": min(len(gpu_tokens), n_trials) if gpu_tokens else 1,
                "completed_trials": len(completed_trials),
                "failed_or_pruned_trials": unsuccessful,
                "target_completed_trials": n_trials,
                "best_value": study.best_value if completed_trials else None,
                "best_params": best_params,
                "best_params_path": str(best_params_path) if best_params_path else None,
            },
            indent=2,
        ),
        flush=True,
    )

    if not args.skip_final_training:
        _run_final_training(config_path, best_params_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune and train the image classifier.")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--skip-final-training", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume the newest Optuna study matching tuning.study_name in the journal.",
    )
    parser.add_argument(
        "--resume-study",
        metavar="NAME",
        help="Resume a specific Optuna study by its full name.",
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--journal-path", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--study-name", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-trials", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--sampler-seed", type=int, default=42, help=argparse.SUPPRESS)
    parser.add_argument(
        "--target-completed-trials", type=int, default=None, help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--max-failed-trials", type=int, default=None, help=argparse.SUPPRESS
    )
    args = parser.parse_args()

    load_environment()
    if args.worker:
        if (
            not args.journal_path
            or not args.study_name
            or args.worker_trials is None
            or args.target_completed_trials is None
            or args.max_failed_trials is None
        ):
            parser.error("Internal tuning worker arguments are incomplete.")
        config_path = Path(args.config).resolve()
        config = load_pipeline_config(config_path)
        _run_worker(
            config=config,
            journal_path=Path(args.journal_path).resolve(),
            study_name=args.study_name,
            n_trials=args.worker_trials,
            sampler_seed=args.sampler_seed,
            target_completed_trials=args.target_completed_trials,
            max_failed_trials=args.max_failed_trials,
        )
        return

    _run_coordinator(args)


if __name__ == "__main__":
    main()
