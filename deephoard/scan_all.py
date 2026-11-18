#!/usr/bin/env python3
"""DeepHoard: scan every downloaded film of a library folder, one after another.

    python -m deephoard.scan_all              # loop until stopped; waits for films that are still downloading
    python -m deephoard.scan_all --list       # what is done / waiting, nothing is run
    python -m deephoard.scan_all --max 3      # stop after three films

Library layout (DEEPHOARD_LIBRARY or --library):
    films.json                      optional: [{"dgs": film number, "title": ..., "priority": number}, ...]
    films/<film>/frames/*.jpg       the film's frames (two pages per image)
    films/<film>/status.json        {"frames": {"done": n, "total": n}}: the film is scanned once done >= total
For each film that is fully downloaded and not scanned yet (no finished entry in the state file, no <film>/DONE in
any DEEPHOARD_EXTRA_RUNS folder):
  1. the surnames of this film: scope.for_film (scan_queries.txt + scan_scope.json)
  2. search --pages <frames> --segmenter rfdetr --name <film> --tag scan   (cuts panels, marks lines with RF-DETR in
     the RF-DETR environment, reads and checks; resumable per frame, so a stopped scan goes on where it was)
  3. the half-page panels of the film are deleted (the frames stay; boxes and the run file are kept).
Order: priority from films.json, highest first. The power level of the scan panel (power.py) is honoured inside
the search and between films; the line marking of a film (a few minutes) is not throttled.
State and log: <out>/scan/scan_all_state.json, scan_all.log, logs/<film>.log.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

from . import config
from . import power as SP
from . import scope as SC

REPO = config.REPO
MK = config.LIBRARY
V4 = config.OUT
OUT = V4 / "scan"
STATE = OUT / "scan_all_state.json"
PY = config.PYTHON


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "scan_all.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def films() -> list[dict]:
    """Fully downloaded films, highest priority first."""
    meta = {}
    try:
        for f in json.loads((MK / "films.json").read_text(encoding="utf-8")):
            meta[str(f["dgs"])] = f
    except (OSError, ValueError):
        pass
    out = []
    fdir = MK / "films"
    if not fdir.is_dir():
        return out
    for d in sorted(fdir.iterdir()):
        try:
            fr = json.loads((d / "status.json").read_text(encoding="utf-8")).get("frames") or {}
        except (OSError, ValueError):
            continue
        if fr.get("total") and fr.get("done", 0) >= fr["total"]:
            m = meta.get(d.name, {})
            try:
                pr = float(m.get("priority") or 0)
            except ValueError:
                pr = 0.0
            out.append({"dgs": d.name, "frames": int(fr["total"]), "title": m.get("title") or d.name, "priority": pr})
    return sorted(out, key=lambda f: (-f["priority"], f["dgs"]))


def run_rows(dgs: str) -> int:
    p = OUT / "runs" / f"{dgs}.jsonl"
    if not p.exists():
        return 0
    with p.open("rb") as f:
        return sum(chunk.count(b"\n") for chunk in iter(lambda: f.read(1 << 22), b""))


def is_done(f: dict, state: dict) -> bool:
    if any((d / f["dgs"] / "DONE").exists() for d in config.EXTRA_RUNS) or state.get(f["dgs"], {}).get("done"):
        return True
    return False


def scan(f: dict, state: dict) -> bool:
    dgs = f["dgs"]
    qs = SC.for_film(dgs, f["title"])
    if not qs:
        log(f"{dgs}: no surnames for this film, skipped")
        state[dgs] = {"done": True, "skipped": "no surnames"}
        return True
    qfile = OUT / "queries" / f"{dgs}.txt"
    qfile.parent.mkdir(parents=True, exist_ok=True)
    qfile.write_text("\n".join(qs) + "\n", encoding="utf-8")
    log(f"{dgs}: start, {f['frames']} frames, surnames: {', '.join(qs)} | {f['title']}")
    t = time.time()
    with (OUT / "logs" / f"{dgs}.log").open("a", encoding="utf-8") as lf:
        r = subprocess.run([str(PY), "-X", "utf8", "-m", "deephoard.search", "--queries", str(qfile),
                            "--pages", str(MK / "films" / dgs / "frames"), "--segmenter", "rfdetr", "--name", dgs,
                            "--out", str(V4), "--tag", "scan", "--top", "40"], stdout=lf, stderr=subprocess.STDOUT, cwd=str(REPO))
    rows = run_rows(dgs)
    if r.returncode != 0:
        n = state.setdefault(dgs, {}).get("fails", 0) + 1
        state[dgs] = {"done": n >= 2, "fails": n, "error": f"exit {r.returncode}"}
        log(f"{dgs}: FAILED (exit {r.returncode}, {rows} frames in the run file, attempt {n}); log {OUT / 'logs' / (dgs + '.log')}")
        return False
    state[dgs] = {"done": True, "frames": rows, "seconds": round(time.time() - t), "queries": qs,
                  "at": time.strftime("%Y-%m-%d %H:%M")}
    shutil.rmtree(V4 / "panels" / dgs, ignore_errors=True)
    log(f"{dgs}: done, {rows} frames in {time.time() - t:.0f} s ({(time.time() - t) / max(rows, 1):.2f} s per frame)")
    return True


def main() -> None:
    global MK, V4, OUT, STATE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--max", type=int, default=0, help="stop after this many films (0 = no limit)")
    ap.add_argument("--library", type=Path, default=None, help="library folder (default DEEPHOARD_LIBRARY)")
    ap.add_argument("--out", type=Path, default=None, help="search output folder (default DEEPHOARD_OUT)")
    a = ap.parse_args()
    if a.library:
        MK = a.library
        SC.FILMS = MK / "films.json"
    if a.out:
        V4 = a.out
        OUT = V4 / "scan"
        STATE = OUT / "scan_all_state.json"
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
    if a.list:
        fs = films()
        todo = [f for f in fs if not is_done(f, state)]
        print(f"downloaded {len(fs)} films, scanned {len(fs) - len(todo)}, waiting {len(todo)} ({sum(f['frames'] for f in todo)} frames)")
        for f in todo[:15]:
            print(" ", f["dgs"], f["frames"], f["priority"], f["title"][:70], "|", ", ".join(SC.for_film(f["dgs"], f["title"])))
        return
    n = 0
    while True:
        SP.gate(0)                       # a pause set in the panel holds here between films
        todo = [f for f in films() if not is_done(f, state)]
        if not todo:
            log("nothing to scan now; waiting 5 min for new downloads")
            time.sleep(300)
            continue
        scan(todo[0], state)
        STATE.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
        n += 1
        if a.max and n >= a.max:
            break


if __name__ == "__main__":
    main()
