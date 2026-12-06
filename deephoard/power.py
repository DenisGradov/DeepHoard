"""Power regulator of the DeepHoard scanner: the search loop calls gate() after every frame and the scan panel
(scan_panel.py, http://localhost:8768/scan.html) writes the level.

Level file: config.POWER_FILE (DEEPHOARD_POWER_FILE, default output/scan_power.json)
    {"level": "max" | "half" | "low" | "pause"}
  max    no waiting
  half   after each frame wait as long as the frame took (GPU busy about half of the time)
  low    wait four times the frame time (GPU busy about a fifth of the time)
  pause  wait until the level changes; nothing is lost, the scan goes on from the same frame
A missing or broken file means max. The level is re-read at most every 2 s. A pause stops the GPU work but the
models stay in video memory (about 8-12 GB); to free the memory stop the scanner, a rerun resumes per frame.

    python -m deephoard.power            # show the level
    python -m deephoard.power half       # set it
"""
from __future__ import annotations

import json
import os
import sys
import time

from . import config

FILE = config.POWER_FILE
LEVELS = {"max": 0.0, "half": 1.0, "low": 4.0, "pause": None}
_cache = ["max", 0.0]


def level() -> str:
    now = time.time()
    if now - _cache[1] > 2:
        try:
            lv = json.loads(FILE.read_text(encoding="utf-8")).get("level")
        except (OSError, ValueError, AttributeError):
            lv = "max"
        _cache[0] = lv if lv in LEVELS else "max"
        _cache[1] = now
    return _cache[0]


def set_level(lv: str) -> None:
    if lv not in LEVELS:
        raise ValueError(lv)
    FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = FILE.with_name(FILE.name + ".tmp")          # whole or not at all: the search reads this file every 2 s
    tmp.write_text(json.dumps({"level": lv, "at": time.strftime("%Y-%m-%d %H:%M:%S")}), encoding="utf-8")
    os.replace(tmp, FILE)
    _cache[1] = 0.0


def gate(busy_s: float) -> float:
    """Call after a unit of work that took busy_s seconds; returns the seconds waited."""
    t = time.time()
    lv = level()
    if lv == "pause":
        print("[power] pause", flush=True)
        try:
            from .device import empty_cache
            empty_cache()
        except Exception:  # noqa: BLE001
            pass
        while level() == "pause":
            time.sleep(2.1)
        print(f"[power] resumed at level {level()}", flush=True)
    else:
        k = LEVELS[lv]
        if k:
            time.sleep(min(60.0, busy_s * k))
    return time.time() - t


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ("-h", "--help"):
        print(__doc__)
        return
    if argv:
        set_level(argv[0])
    print(level())


if __name__ == "__main__":
    main()
