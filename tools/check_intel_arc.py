"""Offline checks of the device choice with Intel Arc (deephoard/device.py, deephoard/segment_rfdetr.py). No card and no
models needed. Run from the checkout with python -m tools.check_intel_arc.
"""
import contextlib
import io
import os
import sys
import tempfile
import types
from pathlib import Path
from unittest.mock import patch

os.environ["DEEPHOARD_DEVICE"] = "cpu"

import torch  # noqa: E402  (after the device is set)

from deephoard import device, segment_rfdetr  # noqa: E402

# DEEPHOARD_DEVICE, CUDA, MPS, XPU usable -> device (None: stops with a message)
DEVICES = [
    ("gpu", True, False, False, "cuda"), ("gpu", False, True, False, "mps"), ("gpu", False, False, True, "xpu"),
    ("gpu", True, False, True, "cuda"), ("xpu", False, False, True, "xpu"), ("xpu", True, False, True, "xpu"),
    ("cuda", True, False, True, "cuda"), ("cpu", False, False, True, "cpu"), ("cpu", False, False, False, "cpu"),
    ("xpu", True, False, False, None), ("cuda", False, False, True, None), ("mps", False, False, True, None),
    ("gpu", False, False, False, None), ("arc", False, False, True, None),
]
# device, processor with bfloat16 instructions -> format
FORMATS = [
    ("xpu", False, torch.bfloat16), ("xpu", True, torch.bfloat16), ("cuda", False, torch.bfloat16),
    ("mps", False, torch.bfloat16), ("cpu", False, torch.float32), ("cpu", True, torch.bfloat16),
]


class Reached(Exception):
    """Line detection got as far as loading its model."""


def detection_device(want, cuda, mps, xpu):
    """The device line detection would load its model on; SystemExit when it refuses."""
    def load(ckpt, device, **kw):
        raise Reached(device)
    fake = types.ModuleType("nafrec.seg_inference")
    fake.load_rfdetr_model, fake.masks_to_polygons, fake.predict_masks = load, None, None
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "a_L.jpg").touch()
        args = ["segment_rfdetr.py", "--ckpt", __file__, "--pages", d, "--out", str(Path(d) / "boxes.jsonl")]
        with patch.object(sys, "argv", args), patch.dict(os.environ, DEEPHOARD_DEVICE=want), \
                patch.dict(sys.modules, {"nafrec": types.ModuleType("nafrec"), "nafrec.seg_inference": fake}), \
                patch("torch.cuda.is_available", return_value=cuda), patch("torch.cuda.get_arch_list", return_value=[]), \
                patch("torch.cuda.get_device_capability", return_value=(9, 0)), \
                patch("torch.cuda.mem_get_info", return_value=(8 << 30, 8 << 30)), \
                patch("torch.cuda.set_per_process_memory_fraction"), \
                patch("torch.backends.mps.is_available", return_value=mps), patch("torch.xpu.is_available", return_value=xpu):
            try:
                segment_rfdetr.main()
            except Reached as e:
                return str(e)
    raise AssertionError("line detection ended without loading its model")


def check():
    for want, cuda, mps, xpu, dev in DEVICES:
        for choose in (device.pick, detection_device):
            case = (choose.__name__, want, cuda, mps, xpu)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    got = choose(want, cuda, mps, xpu)
            except SystemExit as e:
                got = None
                assert isinstance(e.code, str) and want in e.code, case
            assert got == dev, (case, got, dev)
    for dev, has, want in FORMATS:
        with patch.object(device, "cpu_has_bf16", return_value=has):
            assert device.model_dtype(dev) is want, (dev, has)


if __name__ == "__main__":
    check()
    print(f"ok: {len(DEVICES)} device rules in both steps, {len(FORMATS)} formats")
