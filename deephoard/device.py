"""Compute device. DEEPHOARD_DEVICE (config.DEVICE): gpu (default) / cuda / mps / xpu / cpu.

gpu = CUDA, else Apple MPS, else Intel Arc (xpu). There is no silent fall-back to the CPU: without a usable GPU the run
stops with a message, and the CPU is used only when asked for (DEEPHOARD_DEVICE=cpu).
"""
from __future__ import annotations

import platform
import sys

import torch

from . import config

CHOICES = ("gpu", "cuda", "mps", "xpu", "cpu")


def pick(want: str, cuda: bool, mps: bool, xpu: bool = False) -> str:
    """The device for a setting, given what this machine has. Exits when the setting cannot be met."""
    if want not in CHOICES:
        sys.exit(f"DEEPHOARD_DEVICE={want!r}: expected one of {', '.join(CHOICES)}")
    if want == "cpu":
        return "cpu"
    if want in ("gpu", "cuda") and cuda:
        return "cuda"
    if want in ("gpu", "mps") and mps:
        return "mps"
    if want in ("gpu", "xpu") and xpu:
        return "xpu"
    sys.exit(f"DEEPHOARD_DEVICE={want}: not available here (CUDA {'yes' if cuda else 'no'}, MPS {'yes' if mps else 'no'}, "
             f"XPU {'yes' if xpu else 'no'}). "
             "Check the torch build and the driver, or set DEEPHOARD_DEVICE=cpu to run on the CPU (slow).")


def cuda_too_old() -> tuple | None:
    """(card major, minor, oldest supported major, minor) when the NVIDIA card is older than this torch build has code
    for; None when it is fine or cannot be told. torch.cuda.is_available() is True for such a card, and the first step
    on it fails with "no kernel image is available for execution on the device"."""
    try:
        archs = [int(a[3:]) for a in torch.cuda.get_arch_list() if a.startswith("sm_") and a[3:].isdigit()]
        cc = torch.cuda.get_device_capability(0)
    except Exception:  # noqa: BLE001
        return None
    if archs and cc[0] * 10 + cc[1] < min(archs):
        return cc[0], cc[1], min(archs) // 10, min(archs) % 10
    return None


_CUDA = torch.cuda.is_available()
if _CUDA and config.DEVICE in ("gpu", "cuda") and cuda_too_old():
    sys.exit("DEEPHOARD_DEVICE={}: ".format(config.DEVICE) + ("the NVIDIA card is older than this PyTorch build supports "
             "(compute capability {}.{}, the build starts at {}.{}): set DEEPHOARD_DEVICE=cpu to run on the CPU (slow)"
             ).format(*cuda_too_old()))
DEVICE = pick(config.DEVICE, _CUDA, torch.backends.mps.is_available(), torch.xpu.is_available())


def mkldnn_bf16() -> bool:
    return bool(torch.backends.mkldnn.is_available() and torch.ops.mkldnn._is_mkldnn_bf16_supported())


def cpu_has_bf16() -> bool:
    """The processor has bfloat16 instructions of its own. Without them PyTorch still runs bfloat16, but far slower
    than float32. On x86 mkldnn's own check is not enough: it also says yes to AVX-512 processors that only emulate it."""
    if platform.machine().lower() in ("amd64", "x86_64"):
        return torch.cpu._is_avx512_bf16_supported() or torch.cpu._is_amx_tile_supported()
    return mkldnn_bf16()


def model_dtype(device: str) -> torch.dtype:
    """Number format of the large recogniser: bfloat16, or float32 on a processor without bfloat16 instructions."""
    return torch.float32 if device == "cpu" and not cpu_has_bf16() else torch.bfloat16


def synchronize() -> None:
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    elif DEVICE == "mps":
        torch.mps.synchronize()
    elif DEVICE == "xpu":
        torch.xpu.synchronize()


def out_of_memory(e: Exception) -> bool:
    """torch.OutOfMemoryError on CUDA, a RuntimeError "... out of memory" on MPS; Intel's driver has words of its own
    (UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY)."""
    t = str(e).lower()
    return "out of memory" in t or "out_of_device_memory" in t


def empty_cache() -> None:
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    elif DEVICE == "mps":
        torch.mps.empty_cache()
    elif DEVICE == "xpu":
        torch.xpu.empty_cache()


MPS_SPARE = 2 << 30  # Apple: unused memory (bytes) the allocator may hold before it is given back


def trim_cache() -> None:
    """Apple only. PyTorch keeps freed blocks for reuse, and lines of ever new widths need ever new blocks: on a long
    book the unused part grew past 10 GB and the computer swapped, so every frame took longer than the one before.
    Gives the unused blocks back once they pass MPS_SPARE. Does not touch live tensors, so the results are the same."""
    if DEVICE == "mps" and torch.mps.driver_allocated_memory() - torch.mps.current_allocated_memory() > MPS_SPARE:
        torch.mps.empty_cache()
