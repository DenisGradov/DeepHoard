"""Compute device: CUDA, else Apple MPS, else CPU. DEEPHOARD_DEVICE (cuda / mps / cpu) overrides."""
from __future__ import annotations

import os

import torch

DEVICE = os.environ.get("DEEPHOARD_DEVICE") or (
    "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def synchronize() -> None:
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    elif DEVICE == "mps":
        torch.mps.synchronize()


def empty_cache() -> None:
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    elif DEVICE == "mps":
        torch.mps.empty_cache()
