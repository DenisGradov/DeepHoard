"""Offline checks of the number format chosen for the large recogniser (deephoard/device.py). No models needed.

Run from the checkout with python -m tools.check_model_dtype. Add --time to also time both formats on this processor.
"""
import os
import sys
import time
from unittest.mock import patch

os.environ["DEEPHOARD_DEVICE"] = "cpu"

import torch  # noqa: E402  (after the device is set)

from deephoard import device  # noqa: E402

# architecture, AVX-512 BF16, AMX, mkldnn's own answer -> bfloat16 instructions?
CPUS = [
    ("AMD64", False, False, False, False),
    ("AMD64", True, False, True, True),
    ("x86_64", False, True, True, True),
    ("x86_64", False, False, True, False),   # AVX-512 without BF16: mkldnn says yes, but only emulates it
    ("amd64", False, False, True, False),
    ("arm64", False, False, True, True),
    ("aarch64", False, False, False, False),
]
# device, bfloat16 instructions -> format
FORMATS = [
    ("cpu", False, torch.float32),
    ("cpu", True, torch.bfloat16),
    ("cuda", False, torch.bfloat16),
    ("cuda", True, torch.bfloat16),
    ("mps", False, torch.bfloat16),
    ("mps", True, torch.bfloat16),
]


def check():
    for arch, avx, amx, mkldnn, want in CPUS:
        with patch("platform.machine", return_value=arch), \
                patch("torch.cpu._is_avx512_bf16_supported", return_value=avx), \
                patch("torch.cpu._is_amx_tile_supported", return_value=amx), \
                patch.object(device, "mkldnn_bf16", return_value=mkldnn):
            assert device.cpu_has_bf16() is want, (arch, avx, amx, mkldnn)
    for dev, has, want in FORMATS:
        with patch.object(device, "cpu_has_bf16", return_value=has):
            assert device.model_dtype(dev) is want, (dev, has)
    device.cpu_has_bf16()   # the real question to this processor must not fail


@torch.no_grad()
def seconds(dtype):
    layers = torch.nn.Sequential(torch.nn.Linear(1024, 4096), torch.nn.Linear(4096, 1024)).to(dtype)
    x = torch.randn(4, 1024, 1024, dtype=dtype)
    layers(x)
    best = 1e9
    for _ in range(3):
        t = time.perf_counter()
        layers(x)
        best = min(best, time.perf_counter() - t)
    return best


if __name__ == "__main__":
    check()
    print(f"ok; this processor: bfloat16 instructions {device.cpu_has_bf16()}, format {device.model_dtype('cpu')}")
    if "--time" in sys.argv:
        print(f"float32 {1000 * seconds(torch.float32):.0f} ms, bfloat16 {1000 * seconds(torch.bfloat16):.0f} ms")
