"""Which is faster on this computer, the graphics card or the processor: a few seconds of the work the large recogniser
does (its encoder is the longest step of the search), on made-up numbers. No models or scans needed.

Run by app.py after the install and at a start: python -m deephoard.speed_test <cuda / mps / xpu>
The last line printed is JSON: {"gpu": seconds, "cpu": seconds}.
"""
import json
import sys
import time

import torch

from .device import model_dtype, synchronize


def seconds(dev: str) -> float:
    """The best of two passes; the pass before them, in which a driver prepares its programs, does not count."""
    torch.manual_seed(0)
    # two layers of the size of DINOv2-large, two lines of 577 patches
    layer = torch.nn.TransformerEncoderLayer(1024, 16, 4096, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
    net = torch.nn.TransformerEncoder(layer, 2, enable_nested_tensor=False).eval().to(dev, model_dtype(dev))
    x = torch.randn(2, 577, 1024).to(dev, model_dtype(dev))
    best = float("inf")
    with torch.inference_mode():
        for n in range(3):
            t = time.perf_counter()
            y = net(x)
            if dev != "cpu":
                synchronize()
            float(y[0, 0, 0])               # the result is really there
            if n:
                best = min(best, time.perf_counter() - t)
    return best


if __name__ == "__main__":
    print(json.dumps({"gpu": seconds(sys.argv[1]), "cpu": seconds("cpu")}), flush=True)
