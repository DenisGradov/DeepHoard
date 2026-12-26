"""Offline checks for Intel Arc: the device choice (deephoard/device.py, deephoard/segment_rfdetr.py), which torch is
installed and what happens when the Arc version does not work (deephoard/app.py). No card, models or internet needed.
Run from the checkout with python -m tools.check_intel_arc.
"""
import contextlib
import io
import os
import sys
import tempfile
import time
import types
from pathlib import Path
from unittest.mock import patch

os.environ["DEEPHOARD_DEVICE"] = "cpu"
os.environ["DEEPHOARD_OUT"] = tempfile.mkdtemp(prefix="deephoard-check-")      # app.py keeps its settings there
for name in ("DEEPHOARD_PYTHON", "DEEPHOARD_RFDETR_PYTHON", "DEEPHOARD_TORCH_INDEX"):
    os.environ.pop(name, None)

import torch  # noqa: E402  (after the device is set)

from deephoard import app, device, search, segment_rfdetr  # noqa: E402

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
NAMES = {
    "Intel(R) Arc(TM) 140V GPU (16GB)": True, "Intel(R) Arc(TM) Graphics": True, "INTEL ARC A770": True,
    "Intel(R) Iris(R) Xe Graphics": False, "Intel(R) UHD Graphics 620": False, "NVIDIA GeForce RTX 3050 Ti Laptop GPU": False,
    "AMD Radeon(TM) Graphics": False, "Intel(R) Search Adapter": False, "": False,
}
# NVIDIA, Arc, Smart App Control on, its test failed before -> torch of a new installation
BUILDS = [
    (True, False, False, False, "cuda"), (True, True, False, False, "cuda"), (False, False, False, False, "normal"),
    (False, False, True, False, "normal"), (False, True, False, False, "arc"), (False, True, True, False, "normal"),
    (False, True, False, True, "normal"),
]
# Arc, installed torch, sees the card, Smart App Control on, failed before -> what the settings show
OFFERS = [
    (False, "normal", False, False, False, "none"), (True, "arc", True, False, False, "none"),
    (True, "normal", False, False, False, "button"), (True, "normal", False, True, False, "blocked"),
    (True, "normal", False, False, True, "retry"), (True, "arc", False, False, False, "broken"),
    (True, "arc", False, True, False, "broken"),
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
    for name, want in NAMES.items():
        assert app.is_arc(name) is want, name
    for *case, want in BUILDS:
        assert app.torch_build(*case) == want, case
    for *case, want in OFFERS:
        assert app.arc_offer(*case) == want, case


def install(root, swap="", old="", arc="Intel(R) Arc(TM) 140V GPU", nvidia=False, download=True, works=True, locked=False, updated=False):
    """Runs Installer.work with a pretended uv in an empty folder. old: the build that is already installed;
    updated: an update of the program has changed its packages.
    -> (build in each environment, the indexes that were asked, the installer)"""
    asked = []
    for venv, _req in app.Installer.ENVS:
        if old:
            app.venv_python(root / venv).parent.mkdir(parents=True)
            app.venv_python(root / venv).touch()
            if not updated:
                (root / venv / ".installed").touch()
            if old == "arc":
                (root / venv / ".arc").touch()
            (root / venv / "build").write_text(old)

    def make_env(self, uv, venv, req, index):
        asked.append(index)
        if index == app.XPU_INDEX and not download:
            raise RuntimeError("no internet")
        py = app.venv_python(root / venv)
        py.parent.mkdir(parents=True, exist_ok=True)
        py.touch()
        (root / venv / ".installed").touch()
        (root / venv / "build").write_text("arc" if index == app.XPU_INDEX else index or "normal")

    def test_arc(self, py):
        if not works:
            raise app.ArcFailed("blocked")
    rename = Path.rename

    def locked_rename(self, to):
        if locked and self.name == ".venv-rfdetr-new":
            raise PermissionError("in use")
        return rename(self, to)
    app.SETTINGS.set("arc_failed", False)
    inst = app.Installer()
    inst.swap = swap
    with patch.object(app, "REPO", root), patch.object(app, "arc_name", return_value=arc), \
            patch.object(app, "sac_on", return_value=False), patch.object(app, "has_nvidia", return_value=nvidia), \
            patch.object(app, "WIN", True), patch.object(app.config, "RFDETR_PYTHON", app.venv_python(root / ".venv-rfdetr")), \
            patch.object(app, "main_python", return_value=app.venv_python(root / ".venv-htr")), \
            patch.object(app.Installer, "uv", return_value="uv"), patch.object(app.Installer, "make_env", make_env), \
            patch.object(app.Installer, "test_arc", test_arc), patch.object(app.Installer, "models"), \
            patch.object(app.Installer, "e10"), patch.object(app.DEVICE, "probe_async"), patch.object(Path, "rename", locked_rename), \
            patch("sys.platform", "win32"):
        inst.work()
    left = sorted(p.name for p in root.iterdir() if p.name.endswith(("-new", "-old")))
    assert not left, left
    return [(root / v / "build").read_text() if (root / v / "build").exists() else "" for v, _ in app.Installer.ENVS], asked, inst


def check_install():
    X, C = app.XPU_INDEX, app.CUDA_INDEX
    cases = [
        # what, arguments, builds afterwards, indexes asked, told, remembered as failed
        ("new, Arc", {}, "arc", [X, X], "", False),
        ("new, Arc, test fails", {"works": False}, "normal", [X, "", ""], "arc_failed", True),
        ("new, Arc, download fails", {"download": False}, "normal", [X, "", ""], "arc_failed", False),
        ("new, no card: as before", {"arc": ""}, "normal", ["", ""], "", False),
        ("new, NVIDIA: as before", {"arc": "", "nvidia": True}, C, [C, C], "", False),
        ("new, NVIDIA next to Arc: as before", {"nvidia": True}, C, [C, C], "", False),
        ("installed, Arc, button not pressed", {"old": "normal"}, "normal", [], "", False),
        ("button", {"old": "normal", "swap": "arc"}, "arc", [X, X], "", False),
        ("button, test fails", {"old": "normal", "swap": "arc", "works": False}, "normal", [X], "arc_failed", True),
        ("button, download fails", {"old": "normal", "swap": "arc", "download": False}, "normal", [X], "arc_failed", False),
        ("button, a file is in use", {"old": "normal", "swap": "arc", "locked": True}, "normal", [X, X], "arc_failed", False),
        ("update, normal version: stays", {"old": "normal", "updated": True}, "normal", ["", ""], "", False),
        ("update, Arc version", {"old": "arc", "updated": True}, "arc", [X, X], "", False),
        ("update, Arc version, test fails", {"old": "arc", "updated": True, "works": False}, "normal", [X, "", ""], "arc_failed", True),
        ("back to the normal version", {"old": "arc", "swap": "normal"}, "normal", ["", ""], "", False),
    ]
    for what, args, build, asked, told, failed in cases:
        with tempfile.TemporaryDirectory() as d:
            got, idx, inst = install(Path(d), **args)
        assert inst.status == "done" and not inst.swap, (what, inst.status, inst.error)
        assert got == [build, build], (what, got)
        assert idx == asked, (what, idx)
        assert inst.notice == told and app.SETTINGS.get("arc_failed") is failed, (what, inst.notice)
    with tempfile.TemporaryDirectory() as d:       # no internet: the Arc version that is here stays, the person tries again
        got, _idx, inst = install(Path(d), old="arc", updated=True, download=False)
    assert (got, inst.status, inst.notice) == (["arc", "arc"], "error", ""), (got, inst.status)
    return len(cases) + 1


def check_speed():
    """The speed test recommends, the person's choice goes first."""
    # seconds on the card, on the processor, choice in the settings -> recommended, used
    for gpu, cpu, chosen, best, used in [
            (0.1, 1.0, None, "gpu", "gpu"), (1.0, 0.5, None, "cpu", "cpu"), (1.0, 0.9, None, "gpu", "gpu"),
            (0, 0, None, "gpu", "gpu"), (1.0, 0.5, "gpu", "cpu", "gpu"), (0.1, 1.0, "cpu", "gpu", "cpu")]:
        app.SETTINGS.set("device", chosen)
        dev = app.Device()
        dev.info = {"cuda": False, "mps": False, "xpu": True, "name": "Intel(R) Arc(TM) Graphics"}
        dev.speed = {"gpu": gpu, "cpu": cpu}
        with patch.object(app, "_HW", {"kind": "xpu", "name": "Intel(R) Arc(TM) Graphics", "vram_mib": 0}), \
                patch.dict(os.environ, DEEPHOARD_DEVICE=""):
            st = dev.state()
        assert (st["best"], st["choice"]) == (best, used), (gpu, cpu, chosen, st)
    app.SETTINGS.set("device", None)
    for text, want in (("CUDA out of memory.", True), ("level_zero backend failed with error: 39 (UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY)", True),
                       ("shape mismatch", False)):
        assert search.out_of_memory(RuntimeError(text)) is want, text


def check_arc_test():
    """The test of an installed Arc version, with a real process: passes, fails, cannot start, never ends."""
    child = "import subprocess, sys; subprocess.run([sys.executable, '-c', 'import time; time.sleep(60)'])"
    cases = [(sys.executable, "print('Arc test passed: x')", ""), (sys.executable, "assert False, 'no card'", "exit code 1"),
             ("no-such-python", "", "no-such-python"), (sys.executable, child, "no answer in 3 s")]
    for py, code, want in cases:
        with patch.object(app.Installer, "ARC_TEST", code), patch.object(app.Installer, "ARC_TEST_S", 3):
            began, said = time.time(), ""
            try:
                app.Installer().test_arc(Path(py))
            except app.ArcFailed as e:
                said = str(e)
            assert time.time() - began < 25, "the test did not end"
            assert (want in said or py == "no-such-python") if want else not said, (code, said)
            assert not want or said, code


if __name__ == "__main__":
    check()
    n = check_install()
    check_arc_test()
    check_speed()
    print(f"ok: {len(DEVICES)} device rules in both steps, {len(FORMATS)} formats, {len(NAMES)} names, {len(BUILDS)} builds, "
          f"{len(OFFERS)} offers, {n} installations")
