"""Compute device. DEEPHOARD_DEVICE (config.DEVICE): gpu (default) / cuda / mps / cpu.

gpu = CUDA, else Apple MPS. There is no silent fall-back to the CPU: without a usable GPU the run stops with a
message, and the CPU is used only when asked for (DEEPHOARD_DEVICE=cpu).
"""
from __future__ import annotations

import sys

import torch

from . import config

CHOICES = ("gpu", "cuda", "mps", "cpu")


def pick(want: str, cuda: bool, mps: bool) -> str:
    """The device for a setting, given what this machine has. Exits when the setting cannot be met."""
    if want not in CHOICES:
        sys.exit(f"DEEPHOARD_DEVICE={want!r}: expected one of {', '.join(CHOICES)}")
    if want == "cpu":
        return "cpu"
    if want in ("gpu", "cuda") and cuda:
        return "cuda"
    if want in ("gpu", "mps") and mps:
        return "mps"
    sys.exit(f"DEEPHOARD_DEVICE={want}: not available here (CUDA {'yes' if cuda else 'no'}, MPS {'yes' if mps else 'no'}). "
             "Check the torch build and the driver, or set DEEPHOARD_DEVICE=cpu to run on the CPU (slow).")


DEVICE = pick(config.DEVICE, torch.cuda.is_available(), torch.backends.mps.is_available())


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
