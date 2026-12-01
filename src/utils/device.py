"""Device selection helpers."""

import torch


def get_device(preference: str = "auto") -> torch.device:
    """Return the requested device, or the best available device for ``auto``."""
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
