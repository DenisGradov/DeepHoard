#!/usr/bin/env python3
"""Prepare the e10 recogniser for publishing as plain downloadable files, and write the list the browser app reads.

    python -m deephoard.pack_model <e10 folder> <out folder> --base-url <where the files will be served from>

Every file of the model folder is copied to <out folder> as e10-<name>; a file bigger than --part-gb (default 1.9,
under the 2 GB limit of a GitHub release asset) is cut into e10-<name>.001, .002, ... Upload everything from
<out folder> to one place (a GitHub release, any static host) so that each file is at <base-url>/<file name>, and
commit the printed list as data/downloads.json: the app then downloads, joins and checks (sha256) the model on the
first run. Example base URL: https://github.com/<owner>/<repo>/releases/download/models-v1
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--part-gb", type=float, default=1.9)
    ap.add_argument("--prefix", default="e10-")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    limit = int(a.part_gb * 1e9)
    base = a.base_url.rstrip("/")
    files = []
    for src in sorted(p for p in a.model.iterdir() if p.is_file()):
        size = src.stat().st_size
        n = max(1, -(-size // limit))
        h = hashlib.sha256()
        parts = []
        with src.open("rb") as f:
            for k in range(n):
                name = a.prefix + src.name + (f".{k + 1:03d}" if n > 1 else "")
                left = min(limit, size - k * limit)
                with (a.out / name).open("wb") as o:
                    while left:
                        chunk = f.read(min(1 << 22, left))
                        o.write(chunk)
                        h.update(chunk)
                        left -= len(chunk)
                parts.append({"url": f"{base}/{name}", "size": (a.out / name).stat().st_size})
        files.append({"name": src.name, "sha256": h.hexdigest(), "parts": parts})
        print(f"{src.name}: {size} bytes, {n} part(s)", flush=True)
    text = json.dumps({"e10": {"files": files}}, indent=1)
    (a.out / "downloads.json").write_text(text + "\n", encoding="utf-8")
    print(f"list: {a.out / 'downloads.json'} (commit it as data/downloads.json)")


if __name__ == "__main__":
    main()
