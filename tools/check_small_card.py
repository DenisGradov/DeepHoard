"""Offline checks of the rules for small NVIDIA cards: which cards are used, how much memory each step asks for and
what happens when the memory runs out. No card, models or scans needed.

Run from the checkout with python -m tools.check_small_card.
"""
import argparse
import contextlib
import io
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ENV = "DEEPHOARD_DEVICE"

# card MiB, choice in the settings, DEEPHOARD_DEVICE -> device
DEVICES = [
    (4096, "", "", "gpu"), (3900, "", "", "gpu"), (3899, "", "", "cpu"), (3072, "", "", "cpu"), (8192, "", "", "gpu"),
    (0, "", "", "gpu"),                # size not known: tried, as before
    (8192, "cpu", "", "cpu"), (8192, "gpu", "cpu", "cpu"), (3072, "", "cuda", "gpu"), (4096, "cpu", "gpu", "cpu"),
]
# card MiB, free MiB as torch reports it -> half precision? (None: refused)
DETECTION = [(4096, 2747, True), (5499, 5000, True), (5500, 5000, False), (6144, 3500, False), (6144, 3499, None)]
# card MiB, free MiB -> share of the card (None: refused)
SEARCH = [
    (4096, 3976, 0.75), (4096, 3000, 0.61), (4096, 2999, None), (5499, 3000, 0.45), (5500, 4499, None),
    (5500, 4500, 0.55), (6144, 6000, 0.59), (8192, 8000, 0.45), (8192, 4500, 0.37),
]
OOM = "torch.OutOfMemoryError: CUDA out of memory."
# last line of the failed run (None: no failure), chosen device, DEEPHOARD_DEVICE, Stop pressed, card MiB -> job status, runs
ENDS = [
    (None, "gpu", "", False, 4096, "done", 1), (OOM, "gpu", "", False, 4096, "done", 2),
    ("GPU free 2100 MiB < 3000: not starting", "gpu", "", False, 4096, "done", 2),
    # the card memory ran out inside the driver libraries: other words than torch's own
    ("RuntimeError: CUDA error: out of memory", "gpu", "", False, 4096, "done", 2),
    ("RuntimeError: cuDNN error: CUDNN_STATUS_ALLOC_FAILED", "gpu", "", False, 4096, "done", 2),
    ("ValueError", "gpu", "", False, 4096, "error", 1), (OOM, "cpu", "", False, 4096, "error", 1),
    (OOM, "gpu", "cuda", False, 4096, "error", 1), (OOM, "gpu", "", True, 4096, "stopped", 1),
    # a larger card: other programs hold the memory, the person is told (no silent switch to the processor)
    (OOM, "gpu", "", False, 8192, "error", 1), (OOM, "gpu", "", False, 5500, "error", 1), (OOM, "gpu", "", False, 0, "error", 1),
]


def setenv(value):
    os.environ.pop(ENV, None)
    if value:
        os.environ[ENV] = value


def check_devices(app):
    for mib, setting, env, want in DEVICES:
        setenv(env)
        app.SETTINGS.set("device", setting)
        with patch.object(app, "_HW", {"kind": "cuda", "name": "test", "vram_mib": mib}):
            assert app.DEVICE.state()["choice"] == want, (mib, setting, env)
    app.SETTINGS.set("device", "")


def check_detection(seg, ckpt):
    class Reached(Exception):
        """The memory check let the run through."""

    parsed = []
    parse = argparse.ArgumentParser.parse_args

    def keep(self, *a, **k):
        parsed.append(parse(self, *a, **k))
        return parsed[-1]

    setenv("cuda")
    for total, free, want in DETECTION:
        with patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.mem_get_info", return_value=(free << 20, total << 20)), \
                patch("torch.cuda.set_per_process_memory_fraction", side_effect=Reached), \
                patch.object(argparse.ArgumentParser, "parse_args", keep), \
                patch.object(sys, "argv", ["segment", "--pages", ".", "--out", "x", "--ckpt", str(ckpt)]):
            try:
                seg.main()
            except Reached:
                got = parsed[-1].fp16
            except SystemExit:
                got = None
        assert got is want, (total, free, got)


def check_search(engine):
    for total, free, want in SEARCH:
        with patch.object(engine, "DEVICE", "cuda"), patch.object(engine, "gpu_free_mib", return_value=(free, total)), \
                patch("torch.cuda.set_per_process_memory_fraction"), contextlib.redirect_stdout(io.StringIO()):
            try:
                got = round(engine.guard(0.45, 3000), 2)
            except SystemExit:
                got = None
        assert got == want, (total, free, got)


def check_ends(app, root):
    pages = root / "pages"
    pages.mkdir()
    with patch.object(app.Jobs, "loop", lambda self: None):
        jobs = app.JOBS = app.Jobs()
    hold = app.Jobs.hold
    for n, (fail, device, env, stop, mib, status, runs) in enumerate(ENDS):
        setenv(env)
        app.SETTINGS.set("device", device)
        j = {"id": f"job{n}", "name": "test", "pages": str(pages), "queries": ["Иванов"], "status": "queued", "total": 1}
        code = "print('RUN')\n"
        if fail:   # fails on the chosen device, works on the processor after a switch
            code += f"import os, sys\nif {device == 'cpu'} or os.environ.get('{ENV}') != 'cpu': print({fail!r}); sys.exit(1)"

        def held(job, proc, stop=stop):
            hold(jobs, job, proc)
            if stop:
                proc.wait()
                job["status"] = "stopping"

        jobs.jobs = {j["id"]: j}
        jobs.dir(j).mkdir(parents=True, exist_ok=True)      # an older run that ran out of card memory must not count
        (jobs.dir(j) / "log.txt").write_text(f"{OOM}\n", encoding="utf-8")
        with patch.object(app, "_HW", {"kind": "cuda", "name": "test", "vram_mib": mib}), \
                patch.object(app, "wanted", lambda job: list(job["queries"])), patch.object(app, "export_all"), \
                patch.object(jobs, "command", lambda job, q, code=code: [sys.executable, "-c", code]), \
                patch.object(jobs, "hold", held):
            jobs.run_one(j)
        log = (jobs.dir(j) / "log.txt").read_text(encoding="utf-8")
        assert (j["status"], log.count("RUN")) == (status, runs), (fail, device, env, stop, mib, j["status"], log)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        os.environ["DEEPHOARD_OUT"] = str(root / "out")
        setenv("cpu")   # so that the search modules load on a machine without a card
        from deephoard import app, engine, segment_rfdetr
        app.DEVICE.info = {"cuda": True, "mps": False, "name": "test"}
        ckpt = root / "checkpoint.pth"
        ckpt.write_bytes(b"")
        assert engine.SMALL_CARD_MIB == segment_rfdetr.SMALL_CARD_MIB == app.SMALL_CARD_MIB
        check_devices(app)
        check_detection(segment_rfdetr, ckpt)
        check_search(engine)
        check_ends(app, root)
    print("ok")


if __name__ == "__main__":
    main()
