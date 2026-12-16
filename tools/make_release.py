#!/usr/bin/env python3
"""Build the ready-to-run archive for Windows: dist/DeepHoard-windows.zip (attach it to a GitHub release).

    python tools/make_release.py [--uv <uv.exe>]

Inside the archive:
    DeepHoard/DeepHoard.bat      the one thing to double-click (first time: desktop shortcut, then the program)
    DeepHoard/app/...            the repository files (tracked and new ones, nothing ignored)
    DeepHoard/app/bin/uv.exe     the package manager, so the first start downloads nothing but Python and the models
uv.exe is taken from --uv, else from bin/uv.exe of this copy, else downloaded (the pinned UV_VERSION, x86_64,
checked against UV_SHA256).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import subprocess
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# uv, pinned: its version and the sha256 of the archive (from the .sha256 file of that release; docs/developers.md)
UV_VERSION = "0.13.13"
UV_SHA256 = "b656d0fee47bfac6d2656743c74131b248aaadcfa7359fa0b0c05b07d8ed576a"
UV_URL = f"https://github.com/astral-sh/uv/releases/download/{UV_VERSION}/uv-x86_64-pc-windows-msvc.zip"
LAUNCHER = (
    "@echo off\r\n"
    "rem DeepHoard: double-click to start. The first time it makes a shortcut on the desktop.\r\n"
    'cd /d "%~dp0app"\r\n'
    'if not exist "bin\\.shortcut" powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0app\\install.ps1" -NoStart\r\n'
    'call "%~dp0app\\start.bat"\r\n'
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--uv", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=REPO / "dist" / "DeepHoard-windows.zip")
    a = ap.parse_args()
    uv = a.uv or REPO / "bin" / "uv.exe"
    if uv.exists():
        uv_bytes = uv.read_bytes()
    else:
        print("downloading uv ...", flush=True)
        with urllib.request.urlopen(UV_URL, timeout=120) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != UV_SHA256:
            raise SystemExit(f"the downloaded uv {UV_VERSION} does not match its checksum; not using it")
        z = zipfile.ZipFile(io.BytesIO(data))
        uv_bytes = z.read(next(n for n in z.namelist() if n.endswith("uv.exe")))
    out = subprocess.check_output(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=REPO)
    need = "tools/get_lang_models.py"                 # the install button of the Polish and Latin tab runs it
    files = [f for f in out.decode("utf-8").split("\0")
             if f and (f == need or not f.startswith(("tools/", "web/", ".git")))]
    if need not in files:
        raise SystemExit(f"{need} is missing: the Polish and Latin tab could not be installed from this archive")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.writestr("DeepHoard/DeepHoard.bat", LAUNCHER)
        for f in files:
            data = (REPO / f).read_bytes()
            if f.endswith((".bat", ".ps1")):          # these need CRLF whatever the checkout has
                data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            z.writestr("DeepHoard/app/" + f, data)
        z.writestr("DeepHoard/app/bin/uv.exe", uv_bytes)
    print(f"{a.out}: {a.out.stat().st_size / 1e6:.1f} MB, {len(files) + 2} files")


if __name__ == "__main__":
    main()
