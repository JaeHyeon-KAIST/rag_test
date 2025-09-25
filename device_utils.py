"""Utility helpers for selecting the best available torch device."""

try:
    import torch
except ImportError:  # torch might not be installed in some environments
    torch = None


def get_torch_device() -> str:
    """Return the most capable device available for embedding models."""
    if torch is None:
        return "cpu"

    if torch.cuda.is_available():
        return "cuda"

    has_mps = bool(getattr(getattr(torch, "backends", None), "mps", None))
    if has_mps and torch.backends.mps.is_available():
        return "mps"

    return "cpu"
