#!/usr/bin/env python3
"""Upload the Kaggle notebook and start a run using its metadata settings."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path


def main() -> int:
    project_root = Path(__file__).resolve().parent
    kernel_dir = project_root / "kaggle"
    metadata_path = kernel_dir / "kernel-metadata.json"

    if not metadata_path.is_file():
        print(f"Kaggle metadata file not found: {metadata_path}", file=sys.stderr)
        return 1

    kaggle_cli = shutil.which("kaggle")
    if kaggle_cli is None:
        print(
            "Kaggle CLI not found. Install the project requirements and authenticate "
            "the CLI before running this script.",
            file=sys.stderr,
        )
        return 1

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    accelerator = metadata.get("machine_shape")
    if not accelerator:
        print("Set machine_shape in kaggle/kernel-metadata.json first.", file=sys.stderr)
        return 1

    command = [
        kaggle_cli,
        "kernels",
        "push",
        "--path",
        str(kernel_dir),
        "--accelerator",
        accelerator,
    ]
    print(f"Uploading and starting {metadata.get('id', 'Kaggle kernel')} ({accelerator})...")
    return subprocess.run(command, cwd=project_root, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
