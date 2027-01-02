#!/usr/bin/env python3
"""DeepHoard in the browser: install, search and read the finds without a command line.

    python start.py                  # or double-click start.bat (Windows) / start.command (macOS) / start.sh (Linux)
    python -m deephoard.app [--port 8770] [--no-browser]

Standard library only, so any Python 3.9+ can start it; the search itself runs in the two environments that the
page installs on the first run (.venv-htr and .venv-rfdetr, Python 3.12 fetched by uv). The page is served on
127.0.0.1 only. Its text is in Ukrainian; the page itself is deephoard/page.html.

What the page does:
  * first run: creates the environments, installs torch for this machine (CUDA wheels with an NVIDIA card, plain
    wheels on macOS, CPU wheels otherwise) and downloads the public models;
  * a search: surnames + a folder of scans (or a folder of such folders) -> one job per folder, run one after another
    by `python -m deephoard.search --segmenter rfdetr`; a job is resumable, and a second search on the same folder
    adds surnames to the same job (line detection is not repeated);
  * results: the ranked line crops of every surname, read from the job's <surname>.jsonl.
Everything a job writes is in <out>/jobs/<job id>/ (panels, line boxes, runs, reports, log.txt); the scans
themselves are only read. Job list: <out>/app/jobs.json.
"""
from __future__ import annotations

import argparse
import atexit
import csv
import errno
import hashlib
import hmac
import http.client
import json
import math
import mimetypes
import os
import platform
import re
import secrets
import shutil
import signal
import string
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
import zipfile
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

from . import __version__ as VERSION
from . import config
from . import fetch as F
from . import power as SP

REPO = config.REPO
OUT = config.OUT
APP = OUT / "app"
JOBS_DIR = OUT / "jobs"
JOBS_FILE = APP / "jobs.json"
BOOKS_DIR = OUT / "books"            # downloaded books and the pages of converted PDFs
BOOKS_FILE = APP / "books.json"
MARKS_FILE = APP / "marks.json"
FS_COOKIE = APP / "fs_session.txt"   # the FamilySearch session of the person: a secret, never leaves this machine
FS_PACE = APP / "fs_pace.json"       # until when FamilySearch is left alone (F.FsPace)
FS_ANSWERS = APP / "fs_answers.jsonl"   # its refusals word for word: shown by the «Журнал» button, sent nowhere
KEY = "film"                       # run key of every job: ASCII folder and file names whatever the film is called
IMG = (".jpg", ".jpeg", ".png")
TORCH = ["torch==2.11.0", "torchvision==0.26.0"]
CUDA_INDEX = "https://download.pytorch.org/whl/cu128"
CPU_INDEX = "https://download.pytorch.org/whl/cpu"
XPU_INDEX = "https://download.pytorch.org/whl/xpu"       # Intel Arc
ARC_FREE_GB = 7                      # the Arc version is built beside the installed one, which stays until the test passed
UV_PIP = "uv==0.13.13"                  # the uv of install.sh / install.ps1, when none came with the program
WIN = os.name == "nt"


def hf_cache_here() -> None:
    """The models come through the Hugging Face cache (~/.cache/huggingface). Where that folder cannot be written
    (someone else's, or closed by the system), the cache is kept beside the program; the children inherit it."""
    if os.environ.get("HF_HOME") or os.environ.get("HF_HUB_CACHE"):
        return
    own = config.MODELS / "hf"
    if not own.exists():
        hub = Path.home() / ".cache" / "huggingface" / "hub"
        try:
            hub.mkdir(parents=True, exist_ok=True)
            probe = hub / f".deephoard-{os.getpid()}"
            probe.mkdir()
            probe.rmdir()
            return
        except OSError:
            pass
    os.environ["HF_HOME"] = str(own)


hf_cache_here()
LOCK = threading.RLock()


def venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if WIN else "bin/python")


def main_python() -> Path:
    v = os.environ.get("DEEPHOARD_PYTHON")
    return Path(v).expanduser() if v else venv_python(REPO / ".venv-htr")


def safe_name(q: str) -> str:
    return re.sub(r"[^\w-]", "_", q)


def count_lines(path: Path) -> int:
    try:
        with path.open("rb") as f:
            return sum(chunk.count(b"\n") for chunk in iter(lambda: f.read(1 << 22), b""))
    except OSError:
        return 0


def popen(cmd: list[str], **kw) -> subprocess.Popen:
    """A child in its own process group, so the whole tree can be stopped (kill_tree)."""
    if WIN:
        kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    else:
        kw["start_new_session"] = True
    return subprocess.Popen(cmd, **kw)


def kill_tree(p: subprocess.Popen) -> None:
    if p.poll() is not None:
        return
    if WIN:
        subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
    else:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(p.pid, sig)
            except OSError:
                break
            try:
                p.wait(timeout=8)
                break
            except subprocess.TimeoutExpired:
                continue
    try:
        p.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


# ---------------------------------------------------------------- settings

_WRITE = threading.Lock()


def replace(tmp, dst) -> None:
    """os.replace that waits out a short lock on the file (an antivirus, an indexer, a sync folder on Windows)."""
    for i in range(6):
        try:
            return os.replace(tmp, dst)
        except PermissionError:
            if i == 5:
                raise
            time.sleep(0.25)


def write_private(p: Path, text: str) -> None:
    """A file only its owner may read (the settings hold the agents' key; also the FamilySearch session and the key of
    the page), written whole or not at all."""
    with _WRITE:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
            f.write(text)
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        replace(tmp, p)


class Settings:
    """What the person chose on the page (<out>/app/settings.json): power mode, device."""
    lock = threading.Lock()

    def __init__(self):
        self.file = APP / "settings.json"
        try:
            self.data = dict(json.loads(self.file.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            self.data = {}

    def get(self, key: str, default=None):
        return self.data.get(key, default)

    def set(self, key: str, value) -> None:
        with self.lock:                                   # the change and its snapshot together: no older file over a newer
            self.data[key] = value
            write_private(self.file, json.dumps(self.data))


SETTINGS = Settings()


# ---------------------------------------------------------------- installation

_HW: dict | None = None


def mac_arm() -> bool:
    """A Mac with an Apple chip. Asked from the system, not from Python: a program started through Rosetta (an
    Intel build) sees an Intel machine."""
    if sys.platform != "darwin":
        return False
    if platform.machine() == "arm64":
        return True
    try:
        return subprocess.run(["sysctl", "-n", "hw.optional.arm64"], capture_output=True, text=True,
                              timeout=10).stdout.strip() == "1"
    except (OSError, subprocess.TimeoutExpired):
        return False


def hardware() -> dict:
    """The fast device of this machine, known before torch is installed: {"kind": "cuda" / "mps" / "xpu" / "", "name",
    "vram_mib": memory of the NVIDIA card, 0 when not known}."""
    global _HW
    if _HW is None:
        kind = name = ""
        vram = 0
        if sys.platform == "darwin":
            if mac_arm():
                kind, name = "mps", "Apple Silicon"
        else:
            exe = shutil.which("nvidia-smi")
            try:
                out = subprocess.run([exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=20) if exe else None
                if out is not None and out.returncode == 0 and out.stdout.strip():
                    first = out.stdout.strip().splitlines()[0]
                    kind, name = "cuda", first.rsplit(",", 1)[0].strip()
                    m = re.search(r",\s*(\d+)\s*$", first)
                    vram = int(m.group(1)) if m else 0
            except (OSError, subprocess.TimeoutExpired):
                pass
            if not kind and arc_name():
                kind, name = "xpu", arc_name()
        _HW = {"kind": kind, "name": name, "vram_mib": vram}
    return _HW


def is_arc(name: str) -> bool:
    """An Intel Arc by the name its driver gives ("Intel(R) Arc(TM) 140V GPU (16GB)"); Iris Xe and UHD are not."""
    return bool(re.search(r"\bintel\b", name, re.I) and re.search(r"\barc\b", name, re.I))


def arc_name() -> str:
    """The Intel Arc of this Windows computer, '' when there is none. Read from the registry: no driver is woken."""
    if not WIN:
        return ""
    import winreg
    base = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"   # display adapters
    for i in range(20):
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, f"{base}\\{i:04d}") as k:
                name = str(winreg.QueryValueEx(k, "DriverDesc")[0])
        except OSError:
            continue
        if is_arc(name):
            return name
    return ""


def sac_on() -> bool:
    """Smart App Control of Windows 11 is on: it blocks the Arc build of torch (c10_xpu.dll). Only a hint that saves
    the download; whether the build works is decided by Installer.test_arc."""
    if not WIN:
        return False
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\CI\Policy") as k:
            return winreg.QueryValueEx(k, "VerifiedAndReputablePolicyState")[0] == 1       # 0 off, 2 only watches
    except OSError:
        return False


def torch_build(nvidia: bool, arc: bool, sac: bool, test_failed: bool) -> str:
    """Which torch a new installation gets: "cuda" / "arc" / "normal" (what torch_index() gives without a card)."""
    if nvidia:
        return "cuda"
    return "arc" if arc and not sac and not test_failed else "normal"


def arc_offer(arc: bool, build: str, sees_card: bool, sac: bool, failed: bool) -> str:
    """What the settings show about an Intel Arc: "none", "broken" (the Arc version is here and cannot use the card),
    "blocked" (Smart App Control), "retry" (its test failed here before) or "button" (it can be installed)."""
    if not arc or sees_card:
        return "none"
    if build == "arc":
        return "broken"
    return "blocked" if sac else "retry" if failed else "button"


# Measured with the process capped (December 2026): line detection (RF-DETR 2XL) needs about 3.4 GB of card memory and
# the surname search about 2.6-3.3 GB, one after the other. A 6 GB card holds that. On a 4 GB card line detection runs in
# half precision (2.0 GB); when the memory still runs out, the book goes on with the processor (Jobs.run_one). A smaller
# card is not tried.
MIN_VRAM_MIB = 3900
SMALL_CARD_MIB = 5500    # below this the program may finish a book on the processor by itself (engine.py has the same number)
MIN_RAM_GB = 7.5          # "8 GB" machines report a little less


def ram_gb() -> tuple[float, float]:
    """Total and free system memory in GB; (0, 0) when this system does not tell."""
    try:
        if WIN:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
                    (k, ctypes.c_ulonglong) for k in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                                                      "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]
            ms = MEMORYSTATUSEX()
            ms.dwLength = ctypes.sizeof(ms)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                return 0.0, 0.0
            return ms.ullTotalPhys / 2**30, ms.ullAvailPhys / 2**30
        page = os.sysconf("SC_PAGE_SIZE")
        total = os.sysconf("SC_PHYS_PAGES") * page / 2**30
        try:
            free = os.sysconf("SC_AVPHYS_PAGES") * page / 2**30
        except (ValueError, OSError):
            free = 0.0                       # macOS does not have it
        return total, free
    except (ValueError, OSError, AttributeError):
        return 0.0, 0.0


def small_card() -> bool:
    """An NVIDIA card known to have less memory than SMALL_CARD_MIB."""
    hw = hardware()
    return hw["kind"] == "cuda" and 0 < hw["vram_mib"] < SMALL_CARD_MIB


def memory_hint(text: str) -> str:
    """What a failed search ran out of, read from the end of its log: "vram", "ram" or ""."""
    t = text.lower()
    # the card's memory can also run out inside the driver's libraries, with other words than torch's own
    if (any(x in t for x in ("cuda out of memory", "outofmemoryerror", "cuda error: out of memory", "alloc_failed"))
            or re.search(r"gpu free \d+ mib < \d+", t)):
        return "vram"
    if "ur_result_error_out_of_device_memory" in t:      # Intel's driver, in its own words
        return "vram"
    if any(x in t for x in ("memoryerror", "not enough memory", "unable to allocate", "cannot allocate memory",
                            "paging file is too small")):
        return "ram"
    return ""


def has_nvidia() -> bool:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return False
    try:
        return subprocess.run([exe, "-L"], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def torch_index() -> str:
    """Wheel index for torch on this machine ('' = PyPI): CUDA with an NVIDIA card, PyPI on macOS (MPS) and on
    Windows without a card, the CPU index on Linux without a card (PyPI's Linux wheels carry CUDA, 2 GB more)."""
    if os.environ.get("DEEPHOARD_TORCH_INDEX") is not None:
        return os.environ["DEEPHOARD_TORCH_INDEX"]
    if sys.platform == "darwin":
        return ""
    if has_nvidia():
        return CUDA_INDEX
    return CPU_INDEX if sys.platform.startswith("linux") else ""


def own_torch() -> bool:
    """The environments and the torch in them are the program's own, not chosen by hand."""
    return not (os.environ.get("DEEPHOARD_PYTHON") or os.environ.get("DEEPHOARD_RFDETR_PYTHON")
                or os.environ.get("DEEPHOARD_TORCH_INDEX") is not None)


class ArcFailed(RuntimeError):
    """The Arc build of torch was installed and does not work on this computer."""


INSTALL_LOG = APP / "install.log"


def file_tail(p: Path, lines: int, size: int = 60000) -> str:
    try:
        with p.open("rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - size))
            return "\n".join(f.read().decode("utf-8", "replace").splitlines()[-lines:])
    except OSError:
        return ""


def logs_text() -> str:
    """Everything a person may be asked to send when something goes wrong, as one text (the «Журнал» button)."""
    try:
        free = f"{shutil.disk_usage(REPO).free / 1e9:.1f} GB free"
    except OSError:
        free = ""
    dev = DEVICE.state()
    out = [f"DeepHoard, {time.strftime('%Y-%m-%d %H:%M:%S')}",
           f"system: {platform.system()} {platform.release()} {platform.machine()}, Python {platform.python_version()}",
           f"folder: {REPO} ({free})", f"device: {dev['gpu'] or 'cpu'} {dev['name']}, used: {dev['choice']}, faster: {dev['best']}, card memory {dev['vram_gb']} GB, "
           f"RAM {dev['ram_gb']} GB ({dev['ram_free_gb']} free)",
           f"install: {INSTALL.status}, have: {INSTALL.have()}"]
    for title, text in (("install", file_tail(INSTALL_LOG, 150)), ("program", file_tail(REPO / "app.log", 80))):
        if text:
            out += ["", f"==== {title}", text]
    with LOCK:
        jobs = sorted(JOBS.jobs.values(), key=lambda j: j.get("started") or 0)[-2:] if "JOBS" in globals() else []
        books = [b for b in BOOKS.items.values() if b.get("error")][-3:] if "BOOKS" in globals() else []
    for j in jobs:
        text = file_tail(JOBS.dir(j) / "log.txt", 40)
        if text:
            out += ["", f"==== search: {j['name']} ({j['status']})", text]
    for b in books:
        out += ["", f"==== download: {b['name']}: {b['error']}"]
    text = file_tail(FS_ANSWERS, 5)
    if text:
        out += ["", "==== FamilySearch: its last refusals", text]
    return "\n".join(out)


class Installer:
    STEPS = [("uv", "Встановлювач"), ("main", "Основні компоненти"), ("rf", "Компоненти для пошуку рядків"),
             ("models", "Моделі")]

    @staticmethod
    def e10_files() -> list[dict]:
        """Files of the e10 recogniser to download: data/downloads.json (config.DOWNLOADS), written by pack_model.py
            {"e10": {"files": [{"name", "sha256", "parts": [{"url", "size"}, ...]}, ...]}}
        A file bigger than a host allows is cut into parts, joined here. No list = the model is put there by hand."""
        try:
            files = json.loads(config.DOWNLOADS.read_text(encoding="utf-8"))["e10"]["files"]
            ok = re.compile(r"https://|http://(127\.0\.0\.1|localhost)[:/]")
            return [f for f in files if re.fullmatch(r"[\w.-]+", f["name"]) and f["parts"]
                    and re.fullmatch(r"[0-9a-f]{64}", str(f.get("sha256") or "")) and all(ok.match(p["url"]) for p in f["parts"])]
        except (OSError, ValueError, KeyError, TypeError):
            return []

    def fetch(self, f: dict, dest: Path) -> None:
        """Download one file part after part into <dest>.part (a broken download goes on from where it stopped)."""
        parts = f["parts"]
        total = sum(int(p["size"]) for p in parts)
        if dest.exists() and dest.stat().st_size == total:
            return
        tmp = dest.with_name(dest.name + ".part")
        done = min(tmp.stat().st_size, total) if tmp.exists() else 0
        h = hashlib.sha256()
        if done:
            with tmp.open("r+b") as fh:
                fh.truncate(done)
                for chunk in iter(lambda: fh.read(1 << 22), b""):
                    h.update(chunk)
        config.https_setup()
        shown, pos = -1, 0
        self.dl = {"done": done, "total": total}
        with tmp.open("ab") as out:
            for p in parts:
                size = int(p["size"])
                if done >= pos + size:
                    pos += size
                    continue
                if not str(p["url"]).startswith(("https://", "http://")):
                    raise RuntimeError("хибне посилання у списку завантажень")
                fails = 0
                while done < pos + size:         # a stalled or broken connection: go on from the same byte
                    off, before = done - pos, done
                    req = urllib.request.Request(p["url"], headers={"User-Agent": "DeepHoard", **({"Range": f"bytes={off}-"} if off else {})})
                    try:
                        with urllib.request.urlopen(req, timeout=40) as r:
                            if off and r.status != 206:
                                raise RuntimeError("сервер не продовжив завантаження з місця обриву; видаліть файл " + str(tmp) + " і повторіть")
                            for chunk in iter(lambda: r.read(1 << 18), b""):
                                out.write(chunk)
                                h.update(chunk)
                                done += len(chunk)
                                self.dl = {"done": done, "total": total}
                                pct = 100 * done // max(total, 1)
                                if pct >= shown + 5:
                                    shown = pct
                                    self.say(f"{f['name']}: {pct} % з {total / 1e9:.2f} ГБ")
                        if done < pos + size and done == before:
                            raise OSError("the server closed the connection")
                    except (OSError, http.client.HTTPException) as e:
                        if getattr(e, "errno", None) == errno.ENOSPC:
                            raise RuntimeError("на диску закінчилося місце; звільніть місце і натисніть «Спробувати ще раз»") from None
                        fails = 0 if done > before else fails + 1
                        if fails >= 6:
                            raise RuntimeError("завантаження обривається; перевірте інтернет і натисніть «Спробувати ще раз»") from None
                        self.say(f"з'єднання обірвалось ({type(e).__name__}: {str(getattr(e, 'reason', e))[:160]}), продовжуємо з {done / 1e6:.0f} МБ")
                        out.flush()
                        time.sleep(3)
                pos += size
        if done != total or (f.get("sha256") and h.hexdigest() != f["sha256"]):
            tmp.unlink()
            raise RuntimeError(f"файл {f['name']} пошкоджено під час завантаження")
        os.replace(tmp, dest)

    def e10(self) -> None:
        config.E10.mkdir(parents=True, exist_ok=True)
        try:
            for f in self.e10_files():
                self.fetch(f, config.E10 / f["name"])
        finally:
            self.dl = None

    def __init__(self):
        self.status = "idle"                 # idle / running / done / error
        self.step = {k: "wait" for k, _ in self.STEPS}
        self.log: deque = deque(maxlen=300)
        self.error = ""
        self.started = 0.0
        self.dl: dict | None = None          # the file being downloaded right now: {"done", "total"} in bytes
        self.proc: subprocess.Popen | None = None
        self.retorch = False                 # torch is being replaced by its CUDA build (start(torch=True))
        self.swap = ""                       # "arc" / "normal": both environments are being replaced (start(torch=...))
        self.notice = ""                     # "arc_failed": told once on the page (/api/install/seen)

    # what is on disk
    def have(self) -> dict:
        def env(py: Path, var: str, venv: str) -> bool:
            return py.exists() and (bool(os.environ.get(var)) or (REPO / venv / ".installed").exists())
        e10 = config.E10
        ck = config.rfdetr_ckpt()
        return {"main": env(main_python(), "DEEPHOARD_PYTHON", ".venv-htr"),
                "rf": env(config.RFDETR_PYTHON, "DEEPHOARD_RFDETR_PYTHON", ".venv-rfdetr"),
                "crnn": config.CRNN_CKPT.exists(), "rfdetr": bool(ck and ck.exists()),
                "e10": (e10 / "model.safetensors").exists() and (e10 / "config.json").exists()}

    def ready(self) -> bool:
        """Nothing left that the install button can do (e10 counts only when there is a place to download it from)."""
        h = self.have()
        return h["main"] and h["rf"] and h["crnn"] and h["rfdetr"] and (h["e10"] or not (self.e10_files() or config.E10_REPO))

    def say(self, line: str) -> None:
        line = line.rstrip()[:400]
        self.log.append(line)
        if getattr(self, "echo", False):     # an install from the command line (--install)
            print(line, flush=True)
        try:                                 # kept on disk too: the log outlives a restart (logs_text shows it)
            APP.mkdir(parents=True, exist_ok=True)
            with INSTALL_LOG.open("a", encoding="utf-8") as f:
                f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + line + "\n")
        except OSError:
            pass

    def run(self, cmd: list, env: dict | None = None) -> None:
        self.say("$ " + " ".join(str(c) for c in cmd))
        self.proc = popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=str(REPO),
                          env={**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1", **(env or {})},
                          text=True, encoding="utf-8", errors="replace")
        for line in self.proc.stdout:
            if line.strip():
                self.say(line)
        if self.proc.wait() != 0:
            raise RuntimeError(f"команда завершилася з кодом {self.proc.returncode}")

    def uv(self) -> str:
        """uv (it fetches Python 3.12 and installs the packages): the one on PATH, else a private copy from PyPI."""
        name = "uv.exe" if WIN else "uv"
        for exe in (os.environ.get("DEEPHOARD_UV"), REPO / "bin" / name, shutil.which("uv")):
            if exe and Path(exe).exists():
                return str(exe)
        boot = REPO / ".venv-boot"
        ways = [boot / ("Scripts" if WIN else "bin") / name, boot / "pkgs" / "bin" / name]
        for exe in ways:
            if exe.exists():
                return str(exe)
        try:
            self.run([sys.executable, "-m", "venv", boot])
            self.run([venv_python(boot), "-m", "pip", "install", "--disable-pip-version-check", UV_PIP])
            return str(ways[0])
        except (RuntimeError, OSError):      # e.g. Debian/Ubuntu without python3-venv
            self.say("venv не вийшов, пробую pip --target")
        try:
            self.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--target", boot / "pkgs", UV_PIP])
        except (RuntimeError, OSError):
            raise RuntimeError("не вдалося поставити встановлювач uv; перевірте інтернет і повторіть") from None
        return str(ways[1])

    def make_env(self, uv: str, venv: str, req: str, index: str) -> None:
        d = REPO / venv
        py = venv_python(d)
        if d.exists() and not py.exists():
            shutil.rmtree(d)
        if py.exists() and mac_arm():        # an Intel Python left by a start through Rosetta: the models need arm64
            try:
                kind = subprocess.run(["file", "-L", str(py)], capture_output=True, text=True, timeout=10).stdout
                if "arm64" not in kind:
                    shutil.rmtree(d)
            except (OSError, subprocess.TimeoutExpired):
                pass
        if not py.exists():
            want = os.environ.get("DEEPHOARD_PYTHON_VERSION") or ("cpython-3.12-macos-aarch64-none" if mac_arm() else "3.12")
            self.run([uv, "venv", "-p", want, d])
        if index:
            again = ["--reinstall-package", "torch", "--reinstall-package", "torchvision"] if self.retorch else []
            self.run([uv, "pip", "install", "-p", py, *TORCH, "--index-url", index, *again])
        self.run([uv, "pip", "install", "-p", py, "-r", REPO / req])
        (d / ".installed").touch()

    ENVS = ((".venv-htr", "requirements.txt"), (".venv-rfdetr", "requirements-rfdetr.txt"))
    ARC_TEST_S = 180                         # seconds; the first start of torch on a slow disk takes up to a minute
    ARC_TEST = ("import torch, torchvision\n"
                "assert torch.xpu.is_available(), 'torch does not see the card'\n"
                "a = 3 * torch.eye(64, device='xpu', dtype=torch.bfloat16)\n"
                "assert float((a @ a).float().sum()) == 576, 'wrong result on the card'\n"
                "one = torch.ones(1, 1, 8, 8, device='xpu')\n"
                "assert float(torch.nn.functional.conv2d(one, one[:, :, :3, :3]).sum()) == 324, 'wrong result on the card'\n"
                "print('Arc test passed:', torch.xpu.get_device_name(0))\n")

    def test_arc(self, py: Path) -> None:
        """The Arc build of torch loads, sees the card and calculates. In a process of its own: a blocked or missing
        library ends that process, not the program."""
        # A driver in trouble may also wait for ever. The python of an environment starts a second process on Windows:
        # both are ended, and the answer goes to a file, because a pipe would be held open by the one left over.
        log = APP / "arc_test.log"
        APP.mkdir(parents=True, exist_ok=True)
        code = None
        try:
            with log.open("w", encoding="utf-8") as f:
                self.proc = proc = popen([str(py), "-X", "utf8", "-c", self.ARC_TEST], stdout=f, stderr=subprocess.STDOUT, cwd=str(REPO))
                try:
                    code = proc.wait(timeout=self.ARC_TEST_S)
                except subprocess.TimeoutExpired:
                    kill_tree(proc)
                    proc.wait(timeout=30)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise ArcFailed(str(e)[:300]) from None
        out = log.read_text(encoding="utf-8", errors="replace")
        for line in out.splitlines()[-12:]:
            self.say(line)
        if code or "Arc test passed" not in out:
            raise ArcFailed(f"exit code {code}" if code is not None else f"no answer in {self.ARC_TEST_S} s")

    def beside(self, uv: str, n: int, build: str) -> None:
        """Environment n of ENVS in a new folder beside the usual one, tested when it is the Arc build."""
        venv, req = self.ENVS[n]
        new = REPO / (venv + "-new")
        if new.exists():
            shutil.rmtree(new)
        self.make_env(uv, new.name, req, XPU_INDEX if build == "arc" else torch_index())
        if build == "arc":
            self.test_arc(venv_python(new))
            (new / ".arc").touch()

    def take_over(self) -> None:
        """Both new environments take the place of the usual ones, or neither does."""
        done = []
        try:
            for venv, _req in self.ENVS:
                d, new, old = REPO / venv, REPO / (venv + "-new"), REPO / (venv + "-old")
                if old.exists():
                    shutil.rmtree(old)
                if d.exists():
                    d.rename(old)
                done.append((d, new, old))
                new.rename(d)
        except OSError as e:
            for d, new, old in reversed(done):
                if d.exists():
                    d.rename(new)
                if old.exists():
                    old.rename(d)
            raise RuntimeError(f"не вдалося замінити файли: {e}") from None
        for _d, _new, old in done:
            shutil.rmtree(old, ignore_errors=True)

    def drop_new(self) -> None:
        for venv, _req in self.ENVS:
            for _ in range(5):               # files of a process that has just been ended are free a moment later
                shutil.rmtree(REPO / (venv + "-new"), ignore_errors=True)
                if not (REPO / (venv + "-new")).exists():
                    break
                time.sleep(1)

    def models(self) -> None:
        # an exact revision and the hash of the file: both are pickles, which run code when loaded
        code = ("import hashlib, os, shutil, pathlib, sys\n"
                "from huggingface_hub import hf_hub_download as d, snapshot_download as s\n"
                "crnn, e10, repo = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]\n"
                "def get(name, file, rev, sha):\n"
                "    p = d(name, file, revision=rev)\n"
                "    h = hashlib.sha256()\n"
                "    with open(p, 'rb') as f:\n"
                "        for b in iter(lambda: f.read(1 << 20), b''):\n"
                "            h.update(b)\n"
                "    if h.hexdigest() != sha:\n"
                "        os.remove(os.path.realpath(p))\n"
                "        sys.exit(name + ': завантажено не той файл, що очікувався. Спробуйте ще раз.')\n"
                "    return p\n"
                "if not crnn.exists():\n"
                "    crnn.parent.mkdir(parents=True, exist_ok=True)\n"
                "    shutil.copyfile(get('achimrabus/crnn-ctc-russian', 'best_model.pt', 'ebb5fc91eb44f40f049bafd74bc95f7c0e2b1ee8',\n"
                "                        '74482bd0eb8e33b25a197d0452559b888809dd0ae4e014274301a513f553dd32'), crnn)\n"
                "print(get('Kansallisarkisto/rfdetr-textline-textregion-detection-2xl', 'checkpoint_best_total.pth',\n"
                "          '2f33c96baaf4ffa5009d7bd3f2b3af336c7eeb75', 'dd861911e1487f6ad8b5d15a1a6094ba6fe11b638f6305b8c3ec29ef2feffb67'))\n"
                "if repo and not (e10 / 'model.safetensors').exists():\n"
                "    s(repo, local_dir=str(e10))\n")
        self.run([main_python(), "-X", "utf8", "-c", code, config.CRNN_CKPT, config.E10, config.E10_REPO])

    def work(self) -> None:
        try:
            have = self.have()
            index = torch_index()
            self.say(f"система: {platform.system()} {platform.machine()}, torch: {index or 'PyPI'}")
            if sys.platform == "darwin" and not mac_arm():
                # the reading models need a recent torch, and torch is no longer built for Intel Macs
                raise RuntimeError("Цей Mac має процесор Intel. Напряму DeepHoard працює на Mac з процесором Apple (M1 і новіші); "
                                   "на Intel його запускають через Docker: див. README.")
            uv = ""
            build = self.swap                    # "" = the usual way
            # a new installation, or new packages for the Arc version. The usual version changes to it only by the button
            if not build and not self.retorch and not (have["main"] and have["rf"]) and own_torch() and not self.usual_here() \
                    and torch_build(has_nvidia(), bool(arc_name()), sac_on(), bool(SETTINGS.get("arc_failed"))) == "arc":
                build = "arc"
            if build:
                have = self.replace_envs(build, have)
                if self.swap:
                    self.swap = ""
            for key, fn in (("uv", None), ("main", lambda: self.make_env(uv, ".venv-htr", "requirements.txt", index)),
                            ("rf", lambda: self.make_env(uv, ".venv-rfdetr", "requirements-rfdetr.txt", index)),
                            ("models", lambda: (self.models(), None if have["e10"] else self.e10()))):
                if key in ("main", "rf") and have[key] and not self.retorch:
                    self.step[key] = "done"
                    continue
                if key == "uv" and have["main"] and have["rf"] and not self.retorch:
                    self.step[key] = "done"
                    continue
                self.step[key] = "run"
                if key == "uv":
                    uv = self.uv()
                else:
                    fn()
                self.step[key] = "done"
            self.status, self.retorch = "done", False
            self.say("Готово.")
            DEVICE.info = None                   # torch may be another build now: asked again
            DEVICE.probe_async()
        except Exception as e:  # noqa: BLE001  (shown on the page)
            for k, v in self.step.items():
                if v == "run":
                    self.step[k] = "error"
            self.error = str(e)
            self.status = "error"
            self.say(f"ПОМИЛКА: {e}")

    def usual_here(self) -> bool:
        """An environment with the usual torch is on disk (also one whose packages an update has changed)."""
        return any(venv_python(REPO / v).exists() and not (REPO / v / ".arc").exists() for v, _req in self.ENVS)

    def replace_envs(self, build: str, have: dict) -> dict:
        """Both environments with another build of torch, made beside the usual ones; -> what is on disk afterwards.
        When the Arc build does not work, for any reason, the usual ones stay (or are made by the caller) and the
        person is told. When new packages for an Arc version that is here cannot be had, it stays and the install stops
        with the error; when they fail the test, the usual version takes its place."""
        update = build == "arc" and not self.swap and (REPO / self.ENVS[0][0] / ".arc").exists()
        try:
            if update and shutil.disk_usage(REPO).free < ARC_FREE_GB * 1e9:
                raise RuntimeError(f"Звільніть місце на диску: потрібно {ARC_FREE_GB} ГБ.")
            self.step["uv"] = "run"
            uv = self.uv()
            self.step["uv"] = "done"
            for n, key in enumerate(("main", "rf")):
                self.step[key] = "run"
                self.beside(uv, n, build)
                self.step[key] = "done"
            self.take_over()
            if build == "arc":
                SETTINGS.set("arc_failed", False)
        except (RuntimeError, OSError) as e:
            self.drop_new()
            if build != "arc" or update and not isinstance(e, ArcFailed):
                raise
            self.say(f"версія для Intel Arc не запрацювала, лишається звичайна: {e}")
            if isinstance(e, ArcFailed):         # a broken download may be tried again by itself, a failed test may not
                SETTINGS.set("arc_failed", True)
            self.notice = "arc_failed"
            self.step = {k: "wait" for k, _ in self.STEPS}
            if update:
                return self.replace_envs("normal", have)
        return {**have, **{k: v for k, v in self.have().items() if k in ("main", "rf")}}

    def start(self, torch: bool | str = False) -> None:
        """torch: True = put the CUDA build of torch over a CPU one (a card that came after the install); "arc" /
        "normal" = replace both environments by those for Intel Arc or by the usual ones. A retry after an error
        keeps it."""
        if torch is True and torch_index() != CUDA_INDEX:
            raise ValueError("Відеокарту NVIDIA не знайдено.")
        if torch == "arc" and torch_build(has_nvidia(), bool(arc_name()), sac_on(), False) != "arc":
            raise ValueError("Відеокарту Intel Arc не знайдено.")
        with LOCK:
            if self.status == "running":
                return
            if torch in ("arc", "normal"):
                if DEVICE.state()["arc"] not in (("button", "retry") if torch == "arc" else ("broken",)):
                    return                       # nothing to replace
                if JOBS.running:
                    raise ValueError("Спершу зупиніть пошук.")
                if shutil.disk_usage(REPO).free < ARC_FREE_GB * 1e9:
                    raise ValueError(f"Звільніть місце на диску: потрібно {ARC_FREE_GB} ГБ.")
                self.swap = torch
            if torch is True:
                if not DEVICE.state().get("cpu_torch") and not self.retorch:
                    return                       # nothing to replace
                if JOBS.running:                 # its torch files are in use (and locked on Windows)
                    raise ValueError("Спершу зупиніть пошук.")
                self.retorch = True
            if self.status != "error" or not self.started:      # a retry after an error goes on counting the time
                self.started = time.time()
            self.status, self.error, self.notice = "running", "", ""
            self.step = {k: "wait" for k, _ in self.STEPS}
        threading.Thread(target=self.work, daemon=True).start()

    _dirs: dict | None = None

    def uv_dirs(self) -> dict:
        """Where uv keeps its cache and its Python: asked from uv itself (it knows its settings), else its defaults."""
        if self._dirs is None:
            home, env = Path.home(), os.environ
            if WIN:
                d = {"cache": Path(env.get("LOCALAPPDATA") or home / "AppData" / "Local") / "uv" / "cache",
                     "python": Path(env.get("APPDATA") or home / "AppData" / "Roaming") / "uv" / "python"}
            else:
                d = {"cache": Path(env.get("XDG_CACHE_HOME") or home / ".cache") / "uv",
                     "python": Path(env.get("XDG_DATA_HOME") or home / ".local" / "share") / "uv" / "python"}
            d = {"cache": Path(env.get("UV_CACHE_DIR") or d["cache"]), "python": Path(env.get("UV_PYTHON_INSTALL_DIR") or d["python"])}
            name = "uv.exe" if WIN else "uv"
            exe = next((str(x) for x in (env.get("DEEPHOARD_UV"), REPO / "bin" / name, shutil.which("uv")) if x and Path(x).exists()), "")
            for k in (d if exe else ()):
                try:
                    out = subprocess.run([exe, k, "dir"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15)
                    if out.returncode == 0 and out.stdout.strip():
                        d[k] = Path(out.stdout.strip().splitlines()[-1])
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    pass
            Installer._dirs = d
        return self._dirs

    @staticmethod
    def drive(p: Path):
        """The disk a folder is on (the folder may not exist yet: its nearest existing parent)."""
        p = Path(p).absolute()
        while not p.exists() and p.parent != p:
            p = p.parent
        return p, os.stat(p).st_dev

    def disks(self) -> list[dict]:
        """Free space to ask for, disk by disk: the whole install less the parts already here. The environments sit
        beside the program; uv keeps every package in its cache too (linked into the environments on the same disk,
        a second copy on another one) and Python apart; the line detector comes into the Hugging Face cache."""
        envs = (0 if (REPO / ".venv-htr" / ".installed").exists() else 5) + (0 if (REPO / ".venv-rfdetr" / ".installed").exists() else 3)
        ck = config.rfdetr_ckpt()
        hub = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME") or Path(
            os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "huggingface") / "hub")
        uvd = self.uv_dirs()
        parts = [(REPO, envs), (config.E10, 0 if (config.E10 / "model.safetensors").exists() else 2),
                 (hub, 0 if ck and ck.exists() else 1), (uvd["python"], 0 if main_python().exists() else 0.2),
                 (uvd["cache"], None)]
        out: dict = {}
        for path, gb in parts:
            try:
                where, dev = self.drive(path)
            except OSError:
                continue
            if gb is None:                   # the cache: nothing more on the disk of the environments
                gb = 0 if dev == self.drive(REPO)[1] else envs
            if dev not in out:
                try:
                    free = round(shutil.disk_usage(where).free / 1e9, 1)
                except OSError:
                    continue
                out[dev] = {"path": str(path), "free_gb": free, "need_gb": 0.0}
            out[dev]["need_gb"] += gb
        res = list(out.values())
        for i, x in enumerate(res):          # the program's own disk first, asked for at least 2 GB as before
            x["need_gb"] = max(2, math.ceil(x["need_gb"])) if i == 0 else math.ceil(x["need_gb"])
        return [x for x in res if x["need_gb"]]

    def state(self) -> dict:
        h = self.have()
        try:
            disks = self.disks()
        except Exception:  # noqa: BLE001  the free space is a hint: never worth a broken page
            disks = []
        own = disks[0] if disks and disks[0]["path"] == str(REPO) else {}
        short = next((x for x in disks if x["free_gb"] < x["need_gb"]), None)
        free = own.get("free_gb")
        return {"status": self.status, "ready": self.ready(), "have": h,
                "notice": self.notice if self.status == "done" else "",
                "steps": [{"id": k, "title": t, "status": self.step[k]} for k, t in self.STEPS],
                "log": list(self.log)[-60:], "error": self.error, "e10_dir": str(config.E10),
                "e10_download": bool(self.e10_files() or config.E10_REPO), "root": str(REPO), "free_gb": free,
                "need_gb": own.get("need_gb", 2), "short": short, "dl": self.dl if self.status == "running" else None,
                "elapsed": int(time.time() - self.started) if self.status == "running" else 0}


def faster(speed: dict) -> str:
    """What the search should run on by a speed test: "gpu" / "cpu", '' without a result. Close to a draw the card
    wins: it leaves the processor to the person."""
    if not speed.get("gpu") or not speed.get("cpu"):
        return ""
    return "cpu" if speed["cpu"] < 0.8 * speed["gpu"] else "gpu"


class Device:
    """What torch of the main environment sees: asked once in the background (importing torch takes seconds)."""

    def __init__(self):
        self.info: dict | None = None
        self.busy = False
        self.testing = False                 # the speed test is running: no search starts meanwhile
        self.speed: dict = {}                # its result: {"card", "gpu", "cpu"}, seconds
        self.proc: subprocess.Popen | None = None

    def probe(self) -> None:
        # old: an NVIDIA card older than this torch build has code for (a Quadro M2200 of 2017 with torch 2.11: torch
        # says the card is there, and the first step on it fails with "no kernel image is available"). Not used.
        code = ("import json, torch\n"
                "c = torch.cuda.is_available(); m = torch.backends.mps.is_available(); old = False\n"
                "name = torch.cuda.get_device_name(0) if c else ''\n"
                "try:\n"
                "    a = [int(x[3:]) for x in torch.cuda.get_arch_list() if x.startswith('sm_') and x[3:].isdigit()] if c else []\n"
                "    cc = torch.cuda.get_device_capability(0) if a else (0, 0)\n"
                "    old = bool(a) and cc[0] * 10 + cc[1] < min(a)\n"
                "except Exception:\n"
                "    pass\n"
                "x = not c and not m and torch.xpu.is_available()\n"
                "name = torch.xpu.get_device_name(0) if x else name\n"
                "print(json.dumps({'cuda': c and not old, 'mps': m, 'xpu': x, 'name': name, 'old': old,\n"
                "                  'build': torch.version.cuda or ''}))\n")
        try:
            out = subprocess.run([str(main_python()), "-c", code], capture_output=True, text=True, timeout=300)
            info = json.loads(out.stdout.strip().splitlines()[-1])
        except Exception as e:  # noqa: BLE001
            info = {"cuda": False, "mps": False, "name": "", "error": str(e)[:200]}
        self.testing = True                      # before info: the queue starts as soon as info is there
        self.info = info
        try:
            self.speed = self.speed_test()
        except Exception as e:  # noqa: BLE001  without a result the card is used, as before
            INSTALL.say(f"перевірка швидкості не вдалася: {e}")
        self.testing = self.busy = False

    TEST_S = 120                             # seconds for the whole speed test, with the start of torch

    def speed_test(self) -> dict:
        """The card and the processor, timed on the same work (deephoard/speed_test.py). A card that won is not asked
        again; one that lost is, at every start: another program may have kept it busy."""
        st = self.state()
        if not st["gpu"] or st["low_vram"] or os.environ.get("DEEPHOARD_DEVICE", "").strip():
            return {}
        card = f"{st['gpu']} {st['name']}"
        old = SETTINGS.get("speed_test") or {}
        if old.get("card") == card and faster(old) == "gpu":
            return old
        log = APP / "speed_test.log"             # a file, not a pipe: see Installer.test_arc
        APP.mkdir(parents=True, exist_ok=True)
        with log.open("w", encoding="utf-8") as f:
            self.proc = proc = popen([str(main_python()), "-X", "utf8", "-m", "deephoard.speed_test", st["gpu"]],
                                     stdout=f, stderr=subprocess.STDOUT, cwd=str(REPO))
            try:
                code = proc.wait(timeout=self.TEST_S)
            except subprocess.TimeoutExpired:
                kill_tree(proc)
                proc.wait(timeout=30)
                raise RuntimeError(f"no answer in {self.TEST_S} s") from None
        lines = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        if code or not lines:
            raise RuntimeError(lines[-1][:300] if lines else f"exit code {code}")
        res = {"card": card, **json.loads(lines[-1])}
        INSTALL.say(f"швидкість: {st['name']} {res['gpu']:.3f} с, процесор {res['cpu']:.3f} с")
        SETTINGS.set("speed_test", res)
        return res

    def probe_async(self) -> None:
        if self.busy or not main_python().exists():
            return
        self.busy = True
        threading.Thread(target=self.probe, daemon=True).start()

    def kind(self) -> str:
        if not self.info:
            return ""
        return "cuda" if self.info["cuda"] else "mps" if self.info["mps"] else "xpu" if self.info.get("xpu") else "cpu"

    def state(self) -> dict:
        """gpu: the fast device there is ("cuda" / "mps" / "xpu" / ""), by torch once it is installed, by hardware()
        before; choice: what the search will use ("gpu" / "cpu"); arc: see arc_offer."""
        k, hw = self.kind(), hardware()
        gpu = k if k in ("cuda", "mps", "xpu") else "" if k == "cpu" else hw["kind"]
        arc = "none"
        if hw["kind"] == "xpu" and own_torch():
            sac, failed = sac_on(), bool(SETTINGS.get("arc_failed"))
            here = (REPO / ".venv-htr" / ".arc").exists()
            if k:
                arc = arc_offer(True, "arc" if here else "normal", k == "xpu", sac, failed)
            elif not here and (main_python().exists() or torch_build(False, True, sac, failed) != "arc"):
                gpu = ""                         # the usual torch is here, or is what the install will put here
                arc = "blocked" if sac else "none"
        name = ((self.info or {}).get("name") or hw["name"] or "NVIDIA") if gpu == "cuda" else "Apple Silicon" if gpu == "mps" \
            else ((self.info or {}).get("name") or hw["name"] or "Intel Arc") if gpu == "xpu" else ""
        env = os.environ.get("DEEPHOARD_DEVICE", "").strip().lower()
        forced = env == "cpu"
        # a card with too little memory for the models: the search runs on the processor by itself, unless
        # DEEPHOARD_DEVICE asks for the card by name
        vram = hw.get("vram_mib", 0) if gpu == "cuda" else 0
        low_vram = bool(vram and vram < MIN_VRAM_MIB and env not in ("gpu", "cuda"))
        total, free = ram_gb()
        # best: what the speed test found faster; the person's own choice goes before it
        best = "cpu" if not gpu or low_vram else faster(self.speed) or "gpu"
        cpu = not gpu or (SETTINGS.get("device") or best) == "cpu" or forced or low_vram
        # an NVIDIA card that torch does not use: a CPU build of torch (installed when there was no card or driver; it
        # can be replaced from the page), or a CUDA build that cannot reach the card (the driver)
        old = bool((self.info or {}).get("old"))       # a card too old for this torch: nothing to repair or reinstall
        lost = k == "cpu" and hw["kind"] in ("cuda", "mps") and not forced and not old
        own = not (os.environ.get("DEEPHOARD_PYTHON") or os.environ.get("DEEPHOARD_TORCH_INDEX") is not None)
        cpu_torch = bool(lost and hw["kind"] == "cuda" and "error" not in self.info and not self.info.get("build") and own)
        return {"gpu": gpu, "name": name, "choice": "cpu" if cpu else "gpu", "best": best, "testing": self.testing,
                "probed": bool(self.info),
                "broken": bool(lost and not cpu_torch), "cpu_torch": cpu_torch, "old_card": old, "arc": arc,
                "vram_gb": round(vram / 1024, 1), "low_vram": low_vram, "ram_gb": round(total, 1), "ram_free_gb": round(free, 1),
                "low_ram": bool(total and total < MIN_RAM_GB)}

    @staticmethod
    def choose(choice: str) -> None:
        if choice not in ("gpu", "cpu"):
            raise ValueError("unknown device")
        SETTINGS.set("device", choice)


INSTALL = Installer()
DEVICE = Device()


class LatinSetup:
    """The search in Polish and Latin books (search.py --lang pl): can it run on this computer, is it installed, and
    its own install button. It needs only its own models (tools/get_lang_models.py)."""

    def __init__(self):
        self.status = "idle"                 # idle / running / done / error
        self.error = ""

    @staticmethod
    def have() -> dict:
        ver = config.VERIFIER_PL
        return {"reader": config.KRAKEN_PL.exists(),
                "verifier": (ver / "model.safetensors").exists() and (ver / "merged_from.json").exists()}

    def blocked(self) -> str:
        """Why it cannot run here at all ('' = it can): PyTorch has no build for a Mac with an Intel chip."""
        return "intel" if sys.platform == "darwin" and not mac_arm() else ""

    def ready(self) -> bool:
        return all(self.have().values())

    def state(self) -> dict:
        return {"blocked": self.blocked(), "ready": self.ready(), "status": self.status, "error": self.error,
                "line": INSTALL.log[-1] if self.status == "running" and INSTALL.log else ""}

    def start(self) -> None:
        with LOCK:
            if self.status == "running":
                return
            if self.blocked():
                raise ValueError("Пошук у польських і латинських книгах на цьому комп'ютері не працює.")
            if INSTALL.status == "running":
                raise ValueError("Триває встановлення. Дочекайтеся, доки воно закінчиться.")
            if not main_python().exists():
                raise ValueError("Спершу встановіть програму на вкладці «Головна».")
            if JOBS.running:                 # joining the model needs several GB of memory
                raise ValueError("Спершу зупиніть пошук.")
            self.status, self.error = "running", ""
        threading.Thread(target=self.work, daemon=True).start()

    def work(self) -> None:
        try:
            INSTALL.run([main_python(), "-X", "utf8", REPO / "tools" / "get_lang_models.py", "pl"])
            if not self.ready():
                raise RuntimeError("після встановлення бракує файлів")
            self.status = "done"
        except Exception as e:  # noqa: BLE001  (shown on the page)
            self.error, self.status = str(e) or type(e).__name__, "error"
            INSTALL.say(f"ПОМИЛКА: {e}")
        JOBS.wake.set()


LATIN_SETUP = LatinSetup()


# ---------------------------------------------------------------- power

HEADLESS = sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def user_idle_s() -> float | None:
    """Seconds since the person last touched the keyboard or mouse; None when this system cannot tell."""
    try:
        if WIN:
            import ctypes

            class LASTINPUTINFO(ctypes.Structure):
                _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]
            li = LASTINPUTINFO()
            li.cbSize = ctypes.sizeof(li)
            if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(li)):
                return None
            return ((ctypes.windll.kernel32.GetTickCount() - li.dwTime) & 0xFFFFFFFF) / 1000.0
        if sys.platform == "darwin":
            out = subprocess.run(["ioreg", "-c", "IOHIDSystem", "-d", "4"], capture_output=True, text=True, timeout=10).stdout
            m = re.search(r'"HIDIdleTime"\s*=\s*(\d+)', out)
            return int(m.group(1)) / 1e9 if m else None
        exe = None if HEADLESS else shutil.which("xprintidle")
        if exe:
            return int(subprocess.run([exe], capture_output=True, text=True, timeout=10).stdout.strip()) / 1000.0
    except Exception:  # noqa: BLE001
        pass
    return None


class Power:
    """The power mode chosen on the page: pause / low / half / max, or auto (the default).

    auto: while the person is at the computer (keyboard or mouse touched in the last 2 minutes) the search runs at
    half power, so the machine stays usable; when they are away it takes everything. Where idle time cannot be read
    (a server without a screen, Wayland without xprintidle) auto means max."""
    BUSY_S = 120

    def __init__(self):
        self.mode = SETTINGS.get("power", "auto")
        if self.mode not in ("auto", *SP.LEVELS) or self.mode == "pause":     # a pause never outlives the session
            self.mode = "auto"
        self.apply()
        threading.Thread(target=self.loop, daemon=True).start()

    def set(self, mode: str) -> None:
        if mode not in ("auto", *SP.LEVELS):
            raise ValueError("unknown power level")
        self.mode = mode
        SETTINGS.set("power", mode)
        self.apply()

    def apply(self) -> None:
        want = self.mode
        if want == "auto":
            idle = user_idle_s()
            want = "half" if idle is not None and idle < self.BUSY_S else "max"
        if SP.level() != want:
            SP.set_level(want)

    def loop(self) -> None:
        while True:
            time.sleep(5)
            if self.mode == "auto":
                try:
                    self.apply()
                except OSError:
                    pass


POWER: Power


# ---------------------------------------------------------------- jobs

def images_in(d: Path) -> list[str]:
    try:
        return sorted(e.name for e in os.scandir(d) if e.is_file() and e.name.lower().endswith(IMG))
    except OSError:
        return []


def pdfs_in(d: Path) -> list[str]:
    try:
        return sorted(e.name for e in os.scandir(d) if e.is_file() and e.name.lower().endswith(".pdf"))
    except OSError:
        return []


def find_films(root: Path) -> list[Path]:
    """What a search on this folder reads: the folder itself if it holds images (or <folder>/frames does), else its
    PDF files (each is a book, converted to pages before the search), else the same for each of its subfolders."""
    def one(d: Path) -> list[Path]:
        if images_in(d):
            return [d]
        if images_in(d / "frames"):
            return [d / "frames"]
        return [d / n for n in pdfs_in(d)]
    hit = one(root)
    if hit:
        return hit
    out = []
    try:
        subs = sorted(e.path for e in os.scandir(root) if e.is_dir() and not e.name.startswith("."))
    except OSError:
        return []
    for s in subs[:2000]:
        out += one(Path(s))
    return out


def is_pdf(p: Path) -> bool:
    return p.suffix.lower() == ".pdf" and p.is_file()


def pdf_dir(pdf: Path) -> Path:
    """Where the pages of this PDF go."""
    stem = re.sub(r"[^\w-]+", "_", pdf.stem).strip("_")[:50] or "book"
    return BOOKS_DIR / f"{stem}_{hashlib.sha1(str(pdf).encode('utf-8')).hexdigest()[:8]}"


def pdf_progress(out: Path) -> tuple[int, int]:
    """(pages written, pages of the PDF); (0, 0) before the conversion has started."""
    try:
        total = int(json.loads((out / "pages.json").read_text(encoding="utf-8"))["pages"])
    except (OSError, ValueError, KeyError, TypeError):
        return 0, 0
    return (total if (out / ".done").exists() else min(total, len(images_in(out)))), total


def convert_pdf(pdf: Path, out: Path, log=None, holder=None) -> None:
    """PDF -> page images in <out> (deephoard.pdf2img in the main environment); RuntimeError when it fails or is stopped."""
    py = main_python()
    if subprocess.run([str(py), "-c", "import pymupdf"], capture_output=True).returncode != 0:
        INSTALL.run([INSTALL.uv(), "pip", "install", "-p", py, "pymupdf>=1.24"])     # an install made before PDFs were read
    out.mkdir(parents=True, exist_ok=True)
    proc = popen([str(py), "-X", "utf8", "-m", "deephoard.pdf2img", str(pdf), str(out)], stdout=log or subprocess.DEVNULL,
                 stderr=subprocess.STDOUT, cwd=str(REPO), env={**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"})
    if holder:
        holder(proc)
    if proc.wait() != 0 or not (out / ".done").exists():
        raise RuntimeError("не вдалося розкласти PDF на сторінки")


def parse_queries(text: str) -> list[str]:
    out = []
    for x in re.split(r"[\n,;]+", text or ""):
        x = x.strip()
        if x and not x.startswith("#") and x.lower() not in {o.lower() for o in out}:
            out.append(x)
    return out


LATIN = "latin"                       # the id of the tab with Polish and Latin books: a search of its own
LATIN_LETTERS = "a-ząćęłńóśźżäöüéáíúůčšřž"     # the same as of pl in langs.py and badQuery in page.html


def bad_query(q: str, latin: bool = False) -> str:
    """Why this is not a surname the search can take ('' = fine). The page checks the same before sending."""
    if latin:
        if re.search(r"\s", q):
            return f"«{q}»: лише прізвище, одним словом, без імені."
        if not re.fullmatch(f"[{LATIN_LETTERS}-]+", q.lower()):
            return f"«{q}»: на цій вкладці прізвище пишуть латинкою, лише літери та дефіс."
    elif re.search(r"[A-Za-z]", q):
        return f"«{q}»: латинські літери. Книги писані кирилицею, впишіть прізвище кирилицею."
    if re.search(r"\s", q):
        return f"«{q}»: лише прізвище, одним словом, без імені та по батькові."
    if not re.fullmatch(r"[^\W\d_]+(?:-[^\W\d_]+)*", q):
        return f"«{q}»: у прізвищі можуть бути лише літери та дефіс."
    if len(q) < 3:
        return f"«{q}»: надто коротко, потрібно щонайменше 3 літери."
    if len(q) > 40:
        return f"«{q[:40]}…»: надто довго для прізвища."
    return ""


def saved_searches() -> list[dict]:
    """Saved searches shown in the left menu: [{"id", "queries", "books", "created"}, ...]."""
    out = []
    for s in (SETTINGS.get("searches") or []):
        if isinstance(s, dict) and s.get("id"):
            out.append({"id": str(s["id"]),
                        "title": str(s.get("title") or "").strip(),
                        "queries": [str(q) for q in (s.get("queries") or [])],
                        "books": [str(b) for b in (s.get("books") or [])] if "books" in s else None,
                        "created": float(s.get("created") or 0)})
    return out


def active_search_id() -> str:
    """Id of the active saved search, or '' when on the main Home search."""
    sid = str(SETTINGS.get("active_search") or "")
    if sid == LATIN:
        return sid
    if sid and any(s["id"] == sid for s in saved_searches()):
        return sid
    return ""


def home_queries() -> list[str]:
    if "home_queries" not in SETTINGS.data:
        return [str(q) for q in (SETTINGS.get("queries") or [])]
    return [str(q) for q in (SETTINGS.get("home_queries") or [])]


def home_books() -> list[str]:
    if "home_books" not in SETTINGS.data:
        return list(JOBS.jobs.keys()) + list(BOOKS.items.keys())
    return [str(b) for b in (SETTINGS.get("home_books") or [])]


def latin_books() -> list[str]:
    return [str(b) for b in (SETTINGS.get("latin_books") or [])]


def latin_queries() -> list[str]:
    return [str(q) for q in (SETTINGS.get("latin_queries") or [])]


def books_of(sid: str) -> list[str]:
    if not sid:
        return home_books()
    if sid == LATIN:
        return latin_books()
    for s in saved_searches():
        if s["id"] == sid:
            return list(s["books"] or [])
    return home_books()


def active_book_ids() -> set[str]:
    return set(books_of(active_search_id()))


def attach_book(iid: str, sid: str | None = None) -> None:
    """Attach a job/book id to the given search (or the active search if sid is None)."""
    with LOCK:
        target = active_search_id() if sid is None else str(sid or "")
        if target == LATIN:
            if iid not in latin_books():
                SETTINGS.set("latin_books", latin_books() + [iid])
        elif target:
            ss = saved_searches()
            changed = False
            for s in ss:
                if s["id"] == target:
                    bl = list(s["books"] or [])
                    if iid not in bl:
                        bl.append(iid)
                        s["books"] = bl
                        changed = True
                    break
            if changed:
                SETTINGS.set("searches", ss)
        else:
            hb = home_books()
            if iid not in hb:
                hb.append(iid)
                SETTINGS.set("home_books", hb)


def detach_book(iid: str, sid: str | None = None) -> None:
    """Remove a job/book id from the given search (or active search)."""
    with LOCK:
        target = active_search_id() if sid is None else str(sid or "")
        if target == LATIN:
            SETTINGS.set("latin_books", [b for b in latin_books() if b != iid])
        elif target:
            ss = saved_searches()
            changed = False
            for s in ss:
                if s["id"] == target:
                    bl = [b for b in (s["books"] or []) if b != iid]
                    if bl != (s["books"] or []):
                        s["books"] = bl
                        changed = True
                    break
            if changed:
                SETTINGS.set("searches", ss)
        else:
            hb = [b for b in home_books() if b != iid]
            SETTINGS.set("home_books", hb)


def book_owners(iid: str, bref: str = "") -> list[str]:
    """Search ids ('' for Home, or saved search id) that contain this job/book."""
    owners = []
    hb = set(home_books())
    if iid in hb or (bref and bref in hb):
        owners.append("")
    lb = latin_books()
    if iid in lb or (bref and bref in lb):
        owners.append(LATIN)
    for s in saved_searches():
        sb = set(s["books"] or [])
        if iid in sb or (bref and bref in sb):
            owners.append(s["id"])
    return owners


def queries_of(sid: str) -> list[str]:
    if not sid:
        return home_queries()
    if sid == LATIN:
        return latin_queries()
    for s in saved_searches():
        if s["id"] == sid:
            return list(s["queries"])
    return home_queries()


def surnames() -> list[str]:
    """The surnames of the currently active search (Home or a selected saved search)."""
    return queries_of(active_search_id())


def all_surnames() -> list[str]:
    """All surnames across the Home search and all saved searches (deduplicated)."""
    out: list[str] = []
    seen: set[str] = set()
    for qs in [home_queries()] + [s["queries"] for s in saved_searches()] + [latin_queries()]:
        for q in qs:
            ql = q.lower()
            if ql not in seen:
                seen.add(ql)
                out.append(q)
    return out


def migrate_search_books() -> None:
    """Ensure every saved search and Home has its own explicit 'books' list (migrates older settings)."""
    with LOCK:
        ss = saved_searches()
        all_ids = list(JOBS.jobs.keys()) + list(BOOKS.items.keys())
        assigned: set[str] = set(latin_books())
        ss_changed = False
        for s in ss:
            if s["books"] is None:
                q_low = {q.lower() for q in s["queries"]}
                matched = []
                for jid, j in JOBS.jobs.items():
                    j_qs = {q.lower() for q in (j.get("searched") or []) + (j.get("tried") or []) + (j.get("queries") or [])}
                    if j.get("search_id") == s["id"] or (q_low and (j_qs & q_low)):
                        matched.append(jid)
                        assigned.add(jid)
                        if j.get("book"):
                            matched.append(j["book"])
                            assigned.add(j["book"])
                for bid, b in BOOKS.items.items():
                    if b.get("search_id") == s["id"] and bid not in matched:
                        matched.append(bid)
                        assigned.add(bid)
                s["books"] = list(dict.fromkeys(matched))
                ss_changed = True
            else:
                assigned.update(s["books"])
        if ss_changed:
            SETTINGS.set("searches", ss)
        if "home_books" not in SETTINGS.data:
            hb = [i for i in all_ids if i not in assigned]
            SETTINGS.set("home_books", hb)
        else:                                             # a book that is in no search would never be seen again
            hb = home_books()
            seen = assigned | set(hb)
            has_job = {j.get("book") for j in JOBS.jobs.values()}
            lost = [jid for jid, j in JOBS.jobs.items() if jid not in seen and not (j.get("book") and j["book"] in seen)]
            lost += [bid for bid in BOOKS.items if bid not in seen and bid not in has_job]
            if lost:
                SETTINGS.set("home_books", hb + lost)


def book_key(x: dict) -> str:
    """What a book's own choice of surnames is kept under: the FamilySearch film (one film is one book, also when it
    came in parts), else the downloaded book, else the entry itself."""
    b = x if x.get("kind") else BOOKS.items.get(x.get("book") or "") or {}
    if b.get("film"):
        return "fs" + str(b["film"])
    return b.get("id") or x["id"]


def skipped(x: dict) -> list[str]:
    """The surnames of the list this one book is not searched for (the person took them off for it)."""
    return list((SETTINGS.get("skip") or {}).get(book_key(x), []))


def held() -> list[str]:
    """Surnames on hold: kept with their finds, but looked for in no book that has not been read for them yet."""
    return [str(q) for q in (SETTINGS.get("hold") or [])]


def wanted(x: dict) -> list[str]:
    """The surnames this book is searched for: surnames of the searches that contain this book (unless skipped or
    held), plus any surnames already searched/tried for this book so their finds stay."""
    off = {s.lower() for s in skipped(x)}
    hold = {s.lower() for s in held()}
    had = {s.lower() for s in (x.get("searched") or []) + (x.get("tried") or [])}
    bid = x["id"]
    bref = x.get("book") or ""
    owner_low: set[str] = set()
    for oid in book_owners(bid, bref):
        owner_low.update(q.lower() for q in queries_of(oid))
    out = []
    for q in all_surnames():
        ql = q.lower()
        if ql in off or (ql in hold and ql not in had):
            continue
        if ql in had or ql in owner_low:
            out.append(q)
    return out


def folders() -> list[str]:
    """The folders the person added books from (of the tab shown: the Latin one has its own): looked through again for
    new books by one button."""
    return [str(f) for f in (SETTINGS.get(folders_key()) or [])]


def folders_key() -> str:
    return "latin_folders" if active_search_id() == LATIN else "folders"


def remember_folder(path: str) -> None:
    try:
        f = str(Path(path).expanduser().resolve())
    except OSError:
        return
    if f not in folders():
        SETTINGS.set(folders_key(), (folders() + [f])[-200:])


def add_folder(path: str) -> list[dict]:
    out = JOBS.add(path)
    remember_folder(path)
    return out


def rescan_folders() -> dict:
    """Look through the folders added before: new books go into the list, a book that got more scans is read on.
    Nothing already read is read again."""
    before = {i: int(j.get("total") or 0) for i, j in JOBS.jobs.items()}
    seen, gone, new, grown = 0, 0, set(), set()
    for f in folders():
        if not Path(f).is_dir():
            gone += 1
            continue
        seen += 1
        try:
            for j in JOBS.add(f, quiet=True):
                if j["id"] not in before:
                    new.add(j["id"])
                elif int(j.get("total") or 0) > before[j["id"]] and j["status"] == "queued":
                    grown.add(j["id"])
        except ValueError:
            pass                                      # the folder is empty now
    return {"folders": seen, "gone": gone, "new": len(new), "grown": len(grown)}


def any_item(iid: str) -> dict:
    x = JOBS.jobs.get(iid) or BOOKS.items.get(iid)
    if not x:
        raise ValueError("Такої книги немає.")
    return x


def set_skip(iid: str, names: list[str]) -> list[str]:
    """Take these surnames off for one book only (an empty list: it is searched for the whole list again)."""
    with LOCK:
        x = any_item(iid)
        low = {str(n).lower() for n in names}
        act_low = {q.lower() for q in surnames()}
        old_sk = [q for q in skipped(x) if q.lower() not in act_low]
        keep = [q for q in all_surnames() if q.lower() in low or q.lower() in {o.lower() for o in old_sk}]
        sk = dict(SETTINGS.get("skip") or {})
        if keep:
            sk[book_key(x)] = keep
        else:
            sk.pop(book_key(x), None)
        SETTINGS.set("skip", sk)
    JOBS.requery()
    return [q for q in keep if q.lower() in act_low]


def set_hold(names: list[str]) -> list[str]:
    """Put these surnames on hold (and no others): their finds stay, books read from now on are not searched for them."""
    low = {str(n).lower() for n in names}
    keep = [q for q in all_surnames() if q.lower() in low]
    SETTINGS.set("hold", keep)
    JOBS.requery()
    return keep


def tidy_choices() -> None:
    """Drop the choices that no longer mean anything: of surnames taken off all lists, of books that are gone."""
    with LOCK:
        low = {q.lower() for q in all_surnames()}
        keys = {book_key(x) for x in list(JOBS.jobs.values()) + list(BOOKS.items.values())}
        old = SETTINGS.get("skip") or {}
        sk = {k: [q for q in v if q.lower() in low] for k, v in old.items() if k in keys}
        sk = {k: v for k, v in sk.items() if v}
        if sk != old:
            SETTINGS.set("skip", sk)
        hold = [q for q in held() if q.lower() in low]
        if hold != held():
            SETTINGS.set("hold", hold)


def set_surnames(queries: list[str], old: bool = True) -> list[str]:
    """old=False: the surnames that are new in the list are not looked for in the books already read in this search."""
    out: list[str] = []
    for q in queries:
        q = str(q).strip()
        if not q or q.lower() in {o.lower() for o in out}:
            continue
        bad = bad_query(q, active_search_id() == LATIN)
        if bad:
            raise ValueError(bad)
        out.append(q)
    if len(out) > 300:
        raise ValueError("Забагато прізвищ: не більше 300.")
    with LOCK:
        sid = active_search_id()
        prev = {q.lower() for q in surnames()}
        new = [q for q in out if q.lower() not in prev]
        if sid == LATIN:
            SETTINGS.set("latin_queries", out)
        elif sid:
            ss = saved_searches()
            for s in ss:
                if s["id"] == sid:
                    s["queries"] = out
                    break
            SETTINGS.set("searches", ss)
        else:
            SETTINGS.set("home_queries", out)
        SETTINGS.set("queries", all_surnames())
        if new:
            new_low = {q.lower() for q in new}
            h_keep = [q for q in held() if q.lower() not in new_low]
            if h_keep != held():
                SETTINGS.set("hold", h_keep)
            if not old:
                sk = dict(SETTINGS.get("skip") or {})
                act_b = active_book_ids()
                read: dict = {}
                for j in JOBS.jobs.values():
                    if j["id"] in act_b or (j.get("book") and j["book"] in act_b):
                        read[book_key(j)] = read.get(book_key(j), True) and bool(j.get("searched"))
                for k in [k for k, v in read.items() if v]:
                    sk[k] = list(sk.get(k) or []) + [q for q in new if q.lower() not in {s.lower() for s in sk.get(k) or []}]
                SETTINGS.set("skip", sk)
        tidy_choices()
    JOBS.requery()
    return out


def has_paused_in_active() -> int:
    """How many books in the currently active search were paused when switching away."""
    act_b = active_book_ids()
    with LOCK:
        has_job = {j.get("book") for j in JOBS.jobs.values()}
        n = sum(1 for j in JOBS.jobs.values()
                if (j["id"] in act_b or (j.get("book") and j["book"] in act_b))
                and j.get("paused_by_switch") and j["status"] in ("stopped", "stopping"))
        n += sum(1 for b in BOOKS.items.values()
                 if b["id"] not in has_job and b["id"] in act_b
                 and b.get("paused_by_switch") and b["status"] in ("stopped", "stopping"))
        return n


def resume_active_search() -> dict:
    """Resume all books in the currently active search that were paused when switching searches."""
    act_b = active_book_ids()
    j_changed = b_changed = False
    with LOCK:
        for j in JOBS.jobs.values():
            if (j["id"] in act_b or (j.get("book") and j["book"] in act_b)) and j.get("paused_by_switch"):
                j.pop("paused_by_switch", None)
                if j["status"] in ("stopped", "stopping"):
                    j.update(status="queued", error="", queued=time.time())
                j_changed = True
        for b in BOOKS.items.values():
            if b["id"] in act_b and b.get("paused_by_switch"):
                b.pop("paused_by_switch", None)
                if b["status"] in ("stopped", "stopping"):
                    b.update(status="queued", error="", queued=time.time())
                b_changed = True
        if j_changed:
            JOBS.save()
        if b_changed:
            BOOKS.save()
    JOBS.wake.set()
    BOOKS.wake.set()
    return {"ok": True}


def save_home_if_nonempty() -> None:
    """If Home has surnames or books, save it at the top of saved searches and clear Home."""
    hq = home_queries()
    hb = home_books()
    if hq or hb:
        ss = saved_searches()
        ss.insert(0, {"id": "s" + secrets.token_hex(4), "queries": list(hq), "books": list(hb), "created": time.time()})
        SETTINGS.set("searches", ss)
        SETTINGS.set("home_queries", [])
        SETTINGS.set("home_books", [])


def start_new_search() -> dict:
    """Save Home into the left menu (if it has surnames or books) and open a clean Home. Nothing is stopped: the
    books of every search stay in the one queue."""
    with LOCK:
        save_home_if_nonempty()
        SETTINGS.set("active_search", "")
        SETTINGS.set("queries", all_surnames())
        tidy_choices()
    JOBS.requery()
    return {"ok": True}


def select_search(sid: str) -> dict:
    """Switch the search shown: '' for Home, or a saved search id. Only the view changes: nothing is stopped and
    Home stays as it is."""
    sid = str(sid or "").strip()
    with LOCK:
        cur = active_search_id()
        if sid == cur:
            return {"ok": True}
        if sid and sid != LATIN and not any(s["id"] == sid for s in saved_searches()):
            raise ValueError("Такого пошуку немає.")
        SETTINGS.set("active_search", sid)
        SETTINGS.set("queries", all_surnames())
        tidy_choices()
    JOBS.requery()
    JOBS.wake.set()
    BOOKS.wake.set()
    return {"ok": True}


def search_own(sid: str) -> tuple[list[dict], list[dict]]:
    """The books that are in this saved search and in no other one (nor on Home): (searches, downloads without one)."""
    ss = saved_searches()
    mine = set(next((s["books"] or [] for s in ss if s["id"] == sid), []))
    other = set(home_books()) | set(latin_books())
    for s in ss:
        if s["id"] != sid:
            other.update(s["books"] or [])
    has_job = {j.get("book") for j in JOBS.jobs.values()}
    jobs = [j for j in JOBS.jobs.values()
            if (j["id"] in mine or (j.get("book") and j["book"] in mine))
            and not (j["id"] in other or (j.get("book") and j["book"] in other))]
    books = [b for b in BOOKS.items.values() if b["id"] in mine and b["id"] not in other and b["id"] not in has_job]
    return jobs, books


def rename_search(sid: str, title: str) -> dict:
    """Give a saved search a name of the person's own (an empty one brings back the first surname)."""
    sid = str(sid or "").strip()
    title = str(title or "").strip()[:60]
    with LOCK:
        ss = saved_searches()
        hit = next((s for s in ss if s["id"] == sid), None)
        if hit is None:
            raise ValueError("Такого пошуку немає.")
        hit["title"] = title
        SETTINGS.set("searches", ss)
    return {"ok": True, "title": title}


# The person's own verdict on a find (confirmed / false) and a short note, kept apart from the run files so that a
# re-read of the book does not lose them. Key: job | surname | page image.
_MARKS: dict | None = None
_MARKS_REV: dict[str, int] = {}      # per book, grows with every change of its marks: its cached finds depend on it


def marks_rev(jid: str) -> int:
    return _MARKS_REV.get(jid, 0)


def yes_marks(jid: str) -> dict[str, set[str]]:
    """The confirmed finds of one book: surname in lower case -> keys of the finds. A copy."""
    return {q: {k for k, m in ms.items() if m.get("status") == "yes"} for q, ms in book_marks(jid).items()}


def load_marks() -> dict:
    global _MARKS
    if _MARKS is None:
        try:
            _MARKS = dict(json.loads(MARKS_FILE.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            _MARKS = {}
    return _MARKS


_BOOK_KEYS: dict[str, list[str]] | None = None   # book -> the keys of its marks; None = make again


def book_marks(jid: str) -> dict[str, dict[str, dict]]:
    """All marks and notes of one book: surname in lower case -> key of the find -> {"status", "note"}. One pass over
    all marks after a change, not one per book. A copy: the caller may use it outside the lock."""
    global _BOOK_KEYS
    out: dict[str, dict[str, dict]] = {}
    with LOCK:
        marks = load_marks()
        if _BOOK_KEYS is None:
            idx: dict[str, list[str]] = {}
            for k in marks:
                idx.setdefault(k.split("|", 1)[0], []).append(k)
            _BOOK_KEYS = idx
        for k in _BOOK_KEYS.get(jid, ()):
            parts, v = k.split("|", 2), marks[k]
            if len(parts) == 3 and isinstance(v, dict):
                out.setdefault(parts[1], {})[parts[2]] = dict(v)
    return out


def mark_key(jid: str, q: str, image: str) -> str:
    return f"{jid}|{str(q).lower()}|{image}"


def get_mark(jid: str, q: str, image: str) -> dict:
    m = load_marks().get(mark_key(jid, q, image))
    return dict(m) if isinstance(m, dict) else {"status": "", "note": ""}


def set_mark(jid: str, q: str, image: str, status: str | None = None, note: str | None = None) -> dict:
    global _BOOK_KEYS
    if not jid or not q or not image:
        raise ValueError("Недостатньо даних для збереження статусу.")
    if jid not in JOBS.jobs:
        raise ValueError("Такої книги немає.")
    with LOCK:
        marks = load_marks()
        k = mark_key(jid, q, image)
        had, cur = k in marks, dict(marks.get(k) or {})
        if status is not None:
            st = str(status).strip()
            if st not in ("", "yes", "no"):
                raise ValueError("Невідомий статус.")
            cur["status"] = st
        if note is not None:
            cur["note"] = str(note).strip()[:300]
        res = {"status": cur.get("status", ""), "note": cur.get("note", "")}
        if res["status"] or res["note"]:
            marks[k] = res
        else:
            marks.pop(k, None)
        _MARKS_REV[jid] = marks_rev(jid) + 1
        if had != (k in marks):                       # a new status or note of the same find changes no keys
            _BOOK_KEYS = None
        write_private(MARKS_FILE, json.dumps(marks, ensure_ascii=False))
    export_soon()
    return res


_EXPORT_T: threading.Timer | None = None
_EXPORT_FIRST = 0.0                  # the first mark not yet in finds.csv
_EXPORT_L = threading.Lock()
EXPORT_QUIET, EXPORT_MAX = 60.0, 120.0


def export_soon() -> None:
    """Rewrite finds.csv after marks change: a minute after the last one, and during a long run of marks at most two
    minutes after the first (the table is read again from every book, which is not done for every mark)."""
    global _EXPORT_T, _EXPORT_FIRST
    now = time.time()
    with _EXPORT_L:
        if _EXPORT_T is None:
            _EXPORT_FIRST = now
        else:
            _EXPORT_T.cancel()
        _EXPORT_T = threading.Timer(max(0.0, min(now + EXPORT_QUIET, _EXPORT_FIRST + EXPORT_MAX) - now), _export_marks)
        _EXPORT_T.daemon = True
        _EXPORT_T.start()


def _export_marks() -> None:
    global _EXPORT_T
    with _EXPORT_L:
        if _EXPORT_T is threading.current_thread():   # not a newer timer, set while this one was going off
            _EXPORT_T = None
    export_all()


def export_if_stale() -> None:
    """At start: marks set less than a minute before the program closed, or while the table was open in Excel, are not in
    finds.csv yet."""
    try:
        stale = MARKS_FILE.stat().st_mtime > (FINDS.stat().st_mtime if FINDS.exists() else 0)
    except OSError:
        return
    if stale:
        try:
            export_all()
        except Exception as e:  # the table is made again after the next mark or book anyway
            print(f"finds.csv: {e}", flush=True)


def drop_marks(jid: str) -> None:
    """Forget the marks of a deleted book."""
    global _BOOK_KEYS
    with LOCK:
        marks = load_marks()
        gone = [k for k in marks if k.startswith(f"{jid}|")]
        if gone:
            for k in gone:
                del marks[k]
            _MARKS_REV[jid] = marks_rev(jid) + 1
            _BOOK_KEYS = None
            write_private(MARKS_FILE, json.dumps(marks, ensure_ascii=False))


def delete_search(sid: str) -> dict:
    """Delete a saved search from the left menu, with the books that are in no other search (as deleting them one by
    one would: the finds go, scans downloaded by the program go, the person's own folders stay)."""
    sid = str(sid or "").strip()
    with LOCK:
        ss = saved_searches()
        new_ss = [s for s in ss if s["id"] != sid]
        if len(new_ss) == len(ss):
            raise ValueError("Такого пошуку немає.")
        jobs, books = search_own(sid)
        if any(x["status"] in ("running", "stopping") for x in jobs + books):
            raise ValueError("Спершу зупиніть пошук.")
        if active_search_id() == sid:
            SETTINGS.set("active_search", "")
        SETTINGS.set("searches", new_ss)
        for x in jobs:
            JOBS.act(x["id"], "delete")
        for x in books:
            if x["id"] in BOOKS.items:
                BOOKS.act(x["id"], "delete")
        SETTINGS.set("queries", all_surnames())
        tidy_choices()
    JOBS.requery()
    return {"ok": True}


def next_order() -> float:
    """The place at the end of the list (jobs and downloads share one order)."""
    with LOCK:
        xs = [j.get("order", 0) for j in JOBS.jobs.values()] + [b.get("order", 0) for b in BOOKS.items.values()]
        return (max(xs) if xs else 0) + 1


def job_id(src: Path, latin: bool) -> str:
    """The same folder may be in both tabs: it is read by other models there, so it is another job."""
    return "f" + hashlib.sha1((("pl|" if latin else "") + str(src)).encode("utf-8")).hexdigest()[:10]


def own_dir(d: Path, latin: bool) -> Path:
    """Where the program keeps the pages of a book: the Latin tab has its own copy, deleted with its own book."""
    return d.with_name(d.name + "_pl") if latin else d


def weights_of(latin: bool) -> dict:
    """The thresholds of the search: the Polish one has its own."""
    return json.loads((config.WEIGHTS_PL if latin else config.WEIGHTS).read_text(encoding="utf-8"))


def films_info(path: str) -> dict:
    """What a search on this folder would take: the film folders and PDF books, their frame counts, the jobs they have."""
    root = Path(path).expanduser()
    if not path.strip() or not root.is_dir():
        raise ValueError("Папку не знайдено: " + path)
    out = []
    for d in find_films(root):
        d = d.resolve()
        jid = job_id(d, active_search_id() == LATIN)
        pdf = is_pdf(d)
        out.append({"path": str(d), "name": d.stem if pdf else d.parent.name if d.name == "frames" else d.name, "pdf": pdf,
                    "frames": 0 if pdf else len(images_in(d)), "job": jid if jid in JOBS.jobs else ""})
    return {"path": str(root.resolve()), "films": out[:200], "n": len(out), "frames": sum(f["frames"] for f in out),
            "pdfs": sum(f["pdf"] for f in out)}


class Jobs:
    RATIO = {"cut": 0.15, "seg": 1.0, "read": 4.0}      # usual seconds per frame of the stages, relative to each other

    def __init__(self):
        self.samples: deque = deque()          # (time, stage, frames done in it) of the running job, for the time left
        self.spf: dict[str, float] = {}        # seconds per frame of the stages of the running job
        self.jobs: dict[str, dict] = {}
        self.proc: subprocess.Popen | None = None
        self.running: str | None = None
        self.cache: dict[str, tuple[float, dict]] = {}
        try:
            self.jobs = {j["id"]: j for j in json.loads(JOBS_FILE.read_text(encoding="utf-8"))}
        except (OSError, ValueError, KeyError):
            pass
        for j in self.jobs.values():           # the app was closed while these ran: they go on by themselves
            if j["status"] in ("running", "stopping"):
                j["status"] = "queued" if j["status"] == "running" else "stopped"
        for k, j in enumerate(sorted(self.jobs.values(), key=lambda j: j.get("created", 0))):
            j.setdefault("order", k + 1)
        self.fcache: dict[str, tuple[float, dict]] = {}
        self.vcache: dict[str, tuple] = {}              # job -> (state of its two reports, the live part): live()
        self.rcache: dict[tuple[str, str], tuple] = {}  # (job, surname file) -> (file state, lines read, whole, lines)
        self.rlock = threading.Lock()
        self.wake = threading.Event()
        threading.Thread(target=self.loop, daemon=True).start()

    @staticmethod
    def pending(j: dict) -> bool:
        """There are surnames this book has not been searched for yet."""
        done = {q.lower() for q in (j.get("searched") or [])}
        return any(q.lower() not in done for q in j["queries"])

    def requery(self) -> None:
        """The list of surnames changed, or a book's own choice of them: every book gets the surnames it is searched for;
        a finished book with a new surname goes back in line (its lines are already found, only the reading is repeated)."""
        with LOCK:
            for j in self.jobs.values():
                j["queries"] = wanted(j)
                if j["status"] == "done" and self.pending(j):
                    j.update(status="queued", error="")
                elif j["status"] == "queued" and j.get("searched") and j["queries"] and not self.pending(j):
                    j["status"] = "done"                      # it waited only for a surname that is off now
            self.save()
        self.wake.set()

    def save(self) -> None:
        APP.mkdir(parents=True, exist_ok=True)
        tmp = JOBS_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(list(self.jobs.values()), ensure_ascii=False, indent=1), encoding="utf-8")
        replace(tmp, JOBS_FILE)

    @staticmethod
    def dir(job: dict) -> Path:
        return JOBS_DIR / job["id"]

    def add(self, path: str, name: str = "", order: float | None = None, book: str = "", quiet: bool = False, search_id: str | None = None) -> list[dict]:
        """Put a folder of scans (or a folder of such folders, or PDF files) into the list. quiet: a look for new
        books in a folder added before; a book the person stopped stays stopped."""
        root = Path(path).expanduser()
        if not path.strip() or not root.is_dir():
            raise ValueError("Папку не знайдено: " + path)
        latin = (active_search_id() if search_id is None else search_id) == LATIN
        queries = surnames()
        films = find_films(root)
        if not films:
            raise ValueError("У цій папці та в її підпапках немає сканів (jpg, png або PDF).")
        out = []
        with LOCK:
            for src in films:
                src = src.resolve()
                jid = job_id(src, latin)
                pdf = is_pdf(src)
                d = own_dir(pdf_dir(src), latin) if pdf else src          # a PDF is converted to pages there before its search
                ims = images_in(d)
                cut = bool(ims) and all(re.search(r"_[LRF]$", Path(i).stem) for i in ims)    # pages cut already (F = whole)
                own = src.stem if pdf else d.parent.name if d.name == "frames" else d.name
                if d.parent == BOOKS_DIR:                 # a book this program downloaded: its own name
                    own = next((b["name"] for b in BOOKS.items.values() if Path(b["dir"]) == d), own)
                title = name.strip() if name.strip() and len(films) == 1 else own
                total = len({Path(i).stem[:-2] for i in ims}) if cut else len(ims)
                j = self.jobs.get(jid)
                is_new = j is None
                if j:
                    grew = False
                    if ims or Path(j["pages"]) == d:      # else: space saving keeps only the search's own copies
                        grew = total > int(j.get("total") or 0)
                        j.update(total=total, cut=cut, pages=str(d))
                    j.update(queries=wanted(j))
                    self.cache.pop(jid, None)
                    again = j["status"] == "done" and (grew or self.pending(j)) or not quiet and j["status"] in ("new", "stopped", "error")
                else:
                    j = {"id": jid, "name": title or jid, "pages": str(d), "queries": list(queries), "status": "new",
                         "total": total, "cut": cut, "created": time.time(), "pdf": str(src) if pdf else "",
                         "order": order if order is not None and len(films) == 1 else next_order(), "book": book}
                    if latin:
                        j["lang"] = "pl"
                    j["queries"] = wanted(j)                # a book of a film whose surnames were chosen already
                    self.jobs[jid] = j
                    again = True
                if not quiet or is_new:
                    attach_book(j["id"], search_id)
                j["queries"] = wanted(j)
                if again or (j["status"] == "done" and self.pending(j)):
                    j.pop("paused_by_switch", None)
                    j.update(status="queued", error="")
                out.append(j)
            self.save()
        self.wake.set()
        return out

    def act(self, jid: str, action: str) -> None:
        with LOCK:
            j = self.jobs.get(jid)
            if not j:
                raise ValueError("Такого пошуку немає.")
            if action == "stop":
                j.pop("paused_by_switch", None)
                if self.running == jid:              # also between its stages: run_one starts nothing after this
                    j["status"] = "stopping"
                    if self.proc:
                        threading.Thread(target=kill_tree, args=(self.proc,), daemon=True).start()
                elif j["status"] == "queued":
                    j["status"] = "stopped"
            elif action == "run":
                j.pop("paused_by_switch", None)
                if j["status"] not in ("running", "stopping"):
                    j.update(status="queued", error="", queued=time.time())
            elif action == "delete":
                if j["status"] in ("running", "stopping"):
                    raise ValueError("Спершу зупиніть пошук.")
                del self.jobs[jid]
                self.cache.pop(jid, None)
                self.fcache.pop(jid, None)
                self.vcache.pop(jid, None)
                with self.rlock:
                    for k in [k for k in self.rcache if k[0] == jid]:
                        del self.rcache[k]
                drop_marks(jid)
                d = (JOBS_DIR / jid).resolve()
                if d.parent == JOBS_DIR.resolve():
                    shutil.rmtree(d, ignore_errors=True)
                pages = Path(j["pages"]).resolve()
                if j.get("book") in BOOKS.items:         # downloaded by this program: its scans go with it
                    BOOKS.act(j["book"], "delete")
                elif j.get("pdf") and pages.parent == BOOKS_DIR.resolve():
                    shutil.rmtree(pages, ignore_errors=True)
            else:
                raise ValueError("Невідома дія.")
            self.save()
        self.wake.set()

    def command(self, j: dict, queries: list[str]) -> list[str]:
        d = self.dir(j)
        qf = d / "queries.txt"
        qf.write_text("\n".join(queries) + "\n", encoding="utf-8")
        return [str(main_python()), "-X", "utf8", "-m", "deephoard.search", "--queries", str(qf), "--pages", j["pages"],
                "--segmenter", "rfdetr", "--name=" + j["name"], "--key", KEY, "--out", str(d), "--live",
                *(["--lang", j["lang"]] if j.get("lang") else [])]

    def keep_speed(self, j: dict, fresh: bool) -> None:
        """Seconds per frame of the stages on this device, kept for the time left of the next books. A short book has
        no measurement of its own: then the whole run is split by the usual ratio (model loading makes it cautious)."""
        v = dict(self.spf)
        n = int(j.get("total") or 0)
        if not v and fresh and n >= 5:
            unit = (j["finished"] - j["started"]) / n / sum(self.RATIO.values())
            v = {k: unit * r for k, r in self.RATIO.items()}
        if v:
            all_ = dict(SETTINGS.get("speed") or {})
            k0 = list(v)[-1]
            guess = {k: v[k0] / self.RATIO[k0] * r for k, r in self.RATIO.items()}      # stages too short to measure
            all_[self.dev] = {k: round(x, 3) for k, x in {**guess, **(all_.get(self.dev) or {}), **v}.items()}
            SETTINGS.set("speed", all_)

    @staticmethod
    def go_on(j: dict) -> None:
        """Before each stage: a stop pressed in between (status "stopping") ends the job here."""
        if j["status"] == "stopping":
            raise RuntimeError("stopped")

    def hold(self, j: dict, proc: subprocess.Popen) -> None:
        """The child of the running stage, where Stop finds it; a stop pressed while it was being started kills it."""
        with LOCK:
            self.proc = proc
            if j["status"] == "stopping":
                threading.Thread(target=kill_tree, args=(proc,), daemon=True).start()

    def run_one(self, j: dict) -> None:
        d = self.dir(j)
        d.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}
        if not env.get("DEEPHOARD_DEVICE") and DEVICE.state()["choice"] == "cpu":
            env["DEEPHOARD_DEVICE"] = "cpu"          # no card here, or the person chose so: slow, but it runs
        self.samples.clear()
        self.spf.clear()
        self.dev = str(DEVICE.state()["choice"])
        fresh = count_lines(d / "runs" / f"{KEY}.jsonl") == 0      # a whole search, not one more surname in a read book
        ran: list[str] = []
        with LOCK:
            if self.jobs.get(j["id"]) is not j or j["status"] != "queued":
                return                                    # deleted or stopped in the meantime
            if INSTALL.status == "running" or INSTALL.retorch or INSTALL.swap or LATIN_SETUP.status == "running":
                return                                    # torch is being replaced: the job stays queued
            j.update(status="running", started=time.time(), error="")
            self.running = j["id"]
            self.save()
        with (d / "log.txt").open("a", encoding="utf-8") as lf:
            lf.flush()
            log0 = (d / "log.txt").stat().st_size         # this run's part of the log starts here
            lf.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} start: {len(j['queries'])} surnames, {j['pages']}\n")
            lf.flush()
            try:
                if j.get("pdf") and not (Path(j["pages"]) / ".done").exists():
                    self.go_on(j)
                    lf.write(f"PDF -> pages: {j['pdf']}\n")
                    lf.flush()
                    convert_pdf(Path(j["pdf"]), Path(j["pages"]), lf, lambda pr: self.hold(j, pr))
                if j.get("pdf"):
                    j["total"] = len(images_in(Path(j["pages"])))
                    self.cache.pop(j["id"], None)
                ran = list(j["queries"])
                j["tried"] = [q for q in dict.fromkeys(list(j.get("tried") or []) + ran)][-300:]
                self.go_on(j)
                proc = popen(self.command(j, ran), stdout=lf, stderr=subprocess.STDOUT, cwd=str(REPO), env=env)
                self.hold(j, proc)
                code = proc.wait()
                if code and not env.get("DEEPHOARD_DEVICE") and small_card() and memory_hint(self.log_from(j, log0)) == "vram":
                    # a small card is too full: both stages go on from the last finished page, now with the processor.
                    # On a larger card another program holds the memory: the person is told to close it (hint "vram"),
                    # a silent switch would make the book many times slower
                    self.go_on(j)
                    lf.write("not enough card memory: going on with the processor\n")
                    lf.flush()
                    self.spf.clear()
                    self.samples.clear()
                    self.dev = "cpu"
                    proc = popen(self.command(j, ran), stdout=lf, stderr=subprocess.STDOUT, cwd=str(REPO),
                                 env={**env, "DEEPHOARD_DEVICE": "cpu"})
                    self.hold(j, proc)
                    code = proc.wait()
            except (OSError, RuntimeError) as e:
                code = -1
                lf.write(f"cannot run: {e}\n")
        with LOCK:
            closing = CLOSING and j["status"] == "running" and code != 0
            if closing:
                j["status"] = "queued"                    # the program is closing or restarting: it goes on at the next start
                ran = []
            elif j["status"] == "stopping":
                j["status"] = "stopped"
            elif code == 0:
                j.update(finished=time.time(), searched=ran)
                j["queries"] = wanted(j)                  # a surname put on hold while it ran keeps its finds here
                self.keep_speed(j, fresh)
                j["status"] = "queued" if self.pending(j) else "done"      # surnames were added while it ran
                lean_apply(j)
            else:
                j.update(status="error", error=self.tail(j, 3) or f"код виходу {code}", hint=memory_hint(self.tail(j, 40)))
            self.proc, self.running = None, None
            self.cache.pop(j["id"], None)
            if ran:                                       # the history of this book: what was looked for, when, with what end
                run = {"t0": round(j.get("started") or 0), "t1": round(time.time()), "surnames": ran, "frames": int(j.get("total") or 0),
                       "status": j["status"] if j["status"] in ("stopped", "error") else "done", "whole": fresh}
                if run["status"] == "done":
                    f = self.finds(j)
                    run.update(sure=f["sure"], all=f["all"])
                j["runs"] = (list(j.get("runs") or []) + [run])[-30:]
            self.save()
        export_all()

    def loop(self) -> None:
        while True:
            self.wake.wait(timeout=3)
            self.wake.clear()
            if not INSTALL.ready() or not INSTALL.have()["e10"] or INSTALL.status == "running":
                continue
            if not DEVICE.info:
                DEVICE.probe_async()
                continue
            if DEVICE.testing:
                continue
            latin = LATIN_SETUP.ready()               # books of the Latin tab wait until its models are here
            with LOCK:
                todo = sorted((j for j in self.jobs.values() if j["status"] == "queued" and j["queries"] and (latin or not j.get("lang"))),
                              key=lambda j: j.get("order", 0))
            if todo and todo[0]["id"] in self.jobs:
                try:
                    self.run_one(todo[0])
                except Exception as e:  # noqa: BLE001  (a full disk while saving): the queue must go on
                    with LOCK:
                        stop = todo[0]["status"] in ("stopping", "stopped")
                        todo[0].update(status="stopped" if stop else "error", error="" if stop else str(e) or type(e).__name__)
                        self.proc, self.running = None, None
                    time.sleep(5)
                self.wake.set()

    def log_from(self, j: dict, start: int) -> str:
        """The end of the job's log, nothing before byte `start` (an older run may have failed for another reason)."""
        try:
            with (self.dir(j) / "log.txt").open("rb") as f:
                f.seek(0, 2)
                f.seek(max(start, f.tell() - 6000))
                return f.read().decode("utf-8", "replace")
        except OSError:
            return ""

    def tail(self, j: dict, n: int = 3) -> str:
        try:
            with (self.dir(j) / "log.txt").open("rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 6000))
                lines = [l.strip() for l in f.read().decode("utf-8", "replace").splitlines() if l.strip()]
        except OSError:
            return ""
        return "\n".join(lines[-n:])

    def progress(self, j: dict) -> dict:
        """Frames cut / with lines marked / read, counted from the job's files (so a resumed job shows where it is)."""
        now = time.time()
        hit = self.cache.get(j["id"])
        if hit and (now - hit[0] < (2 if j["status"] == "running" else 30)):
            return hit[1]
        d = self.dir(j)
        total = max(1, int(j.get("total") or 0))
        cut = panels = 0
        if j.get("cut"):
            cut, panels = total, 2 * total
        else:
            try:
                for e in os.scandir(d / "panels" / KEY):
                    panels += e.name.endswith((".jpg", ".png"))
                    cut += e.name.endswith(("_R.jpg", "_F.jpg"))        # the last panel of a frame (F = a whole page)
            except OSError:
                pass
        per = max(1.0, panels / cut) if cut else 2.0                    # panels per frame: 2 for spreads, 1 for single pages
        seg = min(total, int(count_lines(d / "rfdetr_boxes" / f"{KEY}.jsonl") / per + 0.5))
        read = min(total, count_lines(d / "runs" / f"{KEY}.jsonl"))
        stage = "read" if read else "seg" if seg else "cut"
        if j["status"] == "done":
            cut = seg = read = total
        pct = 100 * (0.1 * min(cut, total) + 0.35 * seg + 0.55 * read) / total
        p = {"total": total, "cut": min(cut, total), "seg": seg, "read": read, "stage": stage, "pct": round(pct, 1)}
        if j.get("pdf"):                         # the PDF is first laid out into pages: the first 8 % of the bar
            n, N = pdf_progress(Path(j["pages"]))
            ready = j["status"] == "done" or (N > 0 and n >= N)
            p.update(pdf_done=N if ready else n, pdf_total=N, pct=round(8 + 0.92 * pct, 1) if ready else round(8 * n / max(N, 1), 1))
            if not ready:
                p["stage"] = "pdf"
        if j["status"] == "running" and p["stage"] != "pdf":
            # time left: seconds per frame of each stage, measured while that stage runs (the last 5 minutes of it);
            # a stage not reached yet is guessed from a measured one by the usual ratio between the stages
            done = {"cut": p["cut"], "seg": seg, "read": read}
            left = {k: total - v for k, v in done.items()}
            cur = "read" if read or (seg and left["seg"] <= 0) else "seg" if seg or left["cut"] <= 0 else "cut"
            for k in ("cut", "seg"):         # a stage that is over (a frame that cannot be cut stays behind for good)
                if k != cur:
                    left[k] = 0
                else:
                    break
            s = self.samples
            if SP.level() == "pause" or (s and (s[0][1] != cur or done[cur] == s[0][2])):
                s.clear()                    # a pause, a new stage, or it has not moved yet (model loading)
            s.append((now, cur, done[cur]))
            while now - s[0][0] > 300:
                s.popleft()
            t0, _, n0 = s[0]
            if now - t0 >= 6 and done[cur] - n0 >= 2:
                self.spf[cur] = (now - t0) / (done[cur] - n0)
            old = (SETTINGS.get("speed") or {}).get(getattr(self, "dev", ""), {})   # earlier books on this device
            if self.spf:
                k0 = cur if cur in self.spf else list(self.spf)[-1]
                unit = self.spf[k0] / self.RATIO[k0]
                p["eta_s"] = round(sum(left[k] * self.spf.get(k, unit * self.RATIO[k]) for k in left))
            elif all(isinstance(old.get(k), (int, float)) for k in left):
                p["eta_s"] = round(sum(left[k] * old[k] for k in left))
            if cur == "read" and "read" in self.spf:
                p["per_min"] = round(60 / self.spf["read"], 1)
            p["elapsed_s"] = round(now - (j.get("started") or now))
        self.cache[j["id"]] = (now, p)
        return p

    @staticmethod
    def report_state(d: Path) -> tuple:
        """Changes with every write of the final report (summary.json) or of the finds so far (live.json)."""
        out = []
        for n in ("summary.json", "live.json"):
            try:
                st = (d / n).stat()
                out.append((st.st_mtime_ns, st.st_size))
            except OSError:
                out.append(None)
        return tuple(out)

    def live(self, j: dict) -> dict:
        """The finds so far of a book that is not read to its end (search.py --live): {surname in lower case: its entry
        as in summary.json}. A surname that has its final report is not in it: the final report always wins."""
        d = self.dir(j)
        key = self.report_state(d)
        if key[1] is None:
            return {}
        hit = self.vcache.get(j["id"])
        if hit and hit[0] == key:
            return hit[1]
        try:
            out = {r["query"].lower(): r for r in json.loads((d / "live.json").read_text(encoding="utf-8"))["queries"]}
            if key[0]:
                for r in json.loads((d / "summary.json").read_text(encoding="utf-8")).get("queries", []):
                    out.pop(r["query"].lower(), None)
        except (OSError, ValueError, KeyError, TypeError):
            return {}                                       # being written: the next look takes it
        self.vcache[j["id"]] = (key, out)
        return out

    def rows_file(self, j: dict, q: str) -> Path:
        """The lines of one surname in one book, best first: of the final report, or the ones found so far."""
        return self.dir(j) / f"{safe_name(q)}{'.live' if q.lower() in self.live(j) else ''}.jsonl"

    def finds(self, j: dict) -> dict:
        """How many lines passed the thresholds: {"sure", "all", "by"} over all surnames searched in this job."""
        state = self.report_state(self.dir(j))
        if not any(state):
            return {"sure": 0, "all": 0, "by": {}}
        hit = self.fcache.get(j["id"])
        key = (state, tuple(j["queries"]), marks_rev(j["id"]))
        if hit and hit[0] == key:
            return hit[1]
        try:
            qs = self.summary(j["id"], active_only=False)["queries"]
            out = {"sure": sum(q["n2"] for q in qs), "all": sum(q["n5"] for q in qs),
                   "by": {q["q"].lower(): [q["n2"], q["n5"]] for q in qs}}
        except (OSError, ValueError, KeyError, TypeError):
            out = {"sure": 0, "all": 0, "by": {}}
        self.fcache[j["id"]] = (key, out)
        return out

    def entry(self, j: dict) -> dict:
        """One line of the list on the page."""
        x = {k: j.get(k) for k in ("id", "name", "status", "error", "order", "started", "finished")}
        x["hint"] = j.get("hint") or "" if j["status"] == "error" else ""
        b = BOOKS.items.get(j.get("book") or "")
        act_low = {q.lower() for q in surnames()}
        by = self.finds(j)["by"]
        part = {k: v for k, v in self.live(j).items() if k in act_low}
        f_act = {"sure": sum(v[0] for k, v in by.items() if k in act_low),
                 "all": sum(v[1] for k, v in by.items() if k in act_low)}
        x.update(kind=b["kind"] if b else "pdf" if j.get("pdf") else "folder", phase="search", path=j.get("pdf") or j["pages"],
                 progress=self.progress(j), has_results=bool(part) or (self.dir(j) / "summary.json").exists(),
                 live=sum(b["above_5pct"] for v in part.values() for b in v["per_book"].values()) if part else None,
                 finds=f_act, skip=[q for q in skipped(j) if q.lower() in act_low],
                 queries=[q for q in j["queries"] if q.lower() in act_low],
                 can_clean=can_clean(j), read=bool(j.get("searched")), paused=bool(j.get("paused_by_switch")),
                 closed=frame_ranges(b.get("closed")) if b else "")
        if j["status"] in ("running", "stopping"):
            x["tail"] = self.tail(j, 1)
        return x

    # results
    def summary(self, jid: str, active_only: bool = True) -> dict:
        j = self.jobs[jid]
        d = self.dir(j)
        part = self.live(j)
        try:
            s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            if not part:
                raise
            s = {}
        w = weights_of(bool(j.get("lang")))
        qs = []
        cur = {q.lower() for q in j["queries"]}
        if active_only:
            cur &= {q.lower() for q in surnames()}
        thr5 = float(s.get("threshold_5pct", w["threshold_5pct"]))
        thr2 = float(w["threshold_2pct"])
        yes_by_q = yes_marks(jid)                    # summary runs outside the lock: a copy made under it
        for r in s.get("queries", []) + list(part.values()):
            if r["query"].lower() not in cur:        # a surname taken off the list since
                continue
            pb = list(r.get("per_book", {}).values())
            n5 = sum(v["above_5pct"] for v in pb)
            n2 = sum(v["above_2pct"] for v in pb)
            y_imgs = yes_by_q.get(r["query"].lower())
            if y_imgs:
                try:
                    with self.rows_file(j, r["query"]).open(encoding="utf-8") as f:
                        for line in f:
                            row = json.loads(line)
                            img_k = row.get("mid") or row.get("image") or row.get("frame") or ""
                            if img_k in y_imgs:
                                sc = float(row.get("score", 0.0))
                                if sc < thr2:
                                    n2 += 1
                                if sc < thr5:
                                    n5 += 1
                except (OSError, ValueError):
                    pass
            qs.append({"q": r["query"], "frames": sum(v["frames"] for v in pb), "n5": n5, "n2": n2})
        return {"id": jid, "name": j["name"], "queries": qs, "thr5": thr5,
                "thr2": thr2, "note": s.get("note", "")}

    ROWS_KEPT = 100_000                  # lines kept in memory, about 75 MB; the ones used longest ago go first

    def lines(self, jid: str, q: str, limit: int) -> list[tuple]:
        """The first `limit` lines of one surname in one book, read once and kept while its file and crops stay the same.
        The person's marks are not in here: rows() adds them, so a mark never makes a book be read again."""
        j = self.jobs[jid]
        d = self.dir(j)
        f = self.rows_file(j, q)
        live = f.name.endswith(".live.jsonl")
        safe = safe_name(q) + ("_live" if live else "")     # the crops of the finds so far have a folder of their own
        limit = max(0, limit)
        try:
            st = f.stat()
        except OSError:
            return []
        try:                                                # one look at the folder, not one per line; the count is
            crops = set(os.listdir(d / f"{safe}_crops"))    # in the state: a folder time can stay the same on FAT disks
            cm = (d / f"{safe}_crops").stat().st_mtime_ns
        except OSError:
            crops, cm = set(), 0
        state, ck = (st.st_mtime_ns, st.st_size, cm, len(crops)), (jid, safe)
        with self.rlock:
            hit = self.rcache.pop(ck, None)
            if hit and hit[0] == state and (hit[1] >= limit or hit[2]):
                self.rcache[ck] = hit                        # used again: to the end of the line for eviction
                return hit[3][:limit]
        out, whole = [], True
        try:
            with f.open(encoding="utf-8") as fh:
                for k, line in enumerate(fh):
                    if k >= limit:
                        whole = False
                        break
                    r = json.loads(line)
                    c = str(r.get("crop") or "") if live else f"{k:03d}.jpg"
                    bb, sx = r.get("bbox"), r.get("span_x")    # the red box of the crop, in pixels of the panel
                    box = (min(sx), bb[1] - 4, max(sx), bb[3] + 4) if bb and sx and len(bb) == 4 and len(sx) == 2 else ()
                    out.append((r["score"], r["frame"], r["image"], bool(origin(j, r["frame"])), r.get("text", ""),
                                tuple(r.get("mark") or (0, 0)), r.get("form", ""), r.get("top") == "split",
                                bool((r.get("trap") or {}).get("demoted")), f"{safe}_crops/{c}" if c in crops else "",
                                r.get("mid") or r["image"] or r["frame"], box))   # "mid": one more find of the same page
        except (OSError, ValueError):
            return out                                       # a file being written: not kept
        with self.rlock:
            self.rcache[ck] = (state, limit, whole, out)
            total = sum(len(v[3]) for v in self.rcache.values())
            while total > self.ROWS_KEPT and len(self.rcache) > 1:
                old = next(iter(self.rcache))
                total -= len(self.rcache.pop(old)[3])
        return out

    def rows(self, jid: str, q: str, limit: int = 600) -> list[dict]:
        out = []
        for k, (sc, frame, image, org, text, mark, form, split, trap, crop, key, box) in enumerate(self.lines(jid, q, limit)):
            mk = get_mark(jid, q, key)
            out.append({"rank": k + 1, "score": sc, "frame": frame, "image": image, "key": key, "origin": org,
                        "text": text, "mark": list(mark), "form": form, "split": split, "trap": trap,
                        "mark_st": mk.get("status", ""), "note": mk.get("note", ""), "crop": crop, "box": list(box)})
        return out

    def has_find(self, jid: str, q: str, image: str) -> bool:
        """Is there a find of this surname with this key (the page image, or "mid" for one more find of the page)?"""
        try:
            with self.rows_file(self.jobs[jid], q).open(encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    if (r.get("mid") or r.get("image") or r.get("frame") or "") == image:
                        return True
        except (OSError, ValueError):
            pass
        return False

    def image(self, jid: str, kind: str, name: str) -> Path | None:
        j = self.jobs.get(jid)
        if not j:
            return None
        d = self.dir(j)
        if kind == "crop":                                  # "<surname>_crops/007.jpg"
            parts = name.split("/")
            if len(parts) != 2 or not re.fullmatch(r"[^\\/:]+_crops", parts[0]) or parts[0].startswith("."):
                return None
            base = d / parts[0]
            name = parts[1]
        elif kind == "panel":
            base = Path(j["pages"]) if j.get("cut") else d / "panels" / KEY
        else:
            return None
        p = (base / name).resolve()
        return p if p.parent == base.resolve() and p.suffix.lower() in IMG and p.is_file() else None

    def panel_nav(self, jid: str, name: str) -> dict:
        j = self.jobs.get(jid)
        if not j:
            raise ValueError("Такої книги немає.")
        base = Path(j["pages"]) if j.get("cut") else self.dir(j) / "panels" / KEY
        files = sorted(images_in(base), key=lambda s: [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", s)])
        if not files:
            return {"index": -1, "total": 0, "current": name, "prev": "", "next": ""}
        try:
            idx = files.index(name)
        except ValueError:
            idx = -1
        return {"index": idx, "total": len(files), "current": name,
                "prev": files[idx - 1] if idx > 0 else "",
                "next": files[idx + 1] if 0 <= idx < len(files) - 1 else ""}


JOBS: Jobs


# ---------------------------------------------------------------- getting books

def book_folder(title: str) -> str:
    """The folder of a downloaded book: its title, made safe. A long title is cut and gets a mark of its own, so two
    titles that differ only at the end (the year) stay two books."""
    name = re.sub(r"[^\w-]+", "_", title).strip("_") or "book"
    return name if len(name) <= 60 else name[:52] + "_" + hashlib.sha1(title.encode("utf-8")).hexdigest()[:7]


class Wake:
    """One event for each download loop: set() wakes them all, each loop waits for and clears its own."""

    def __init__(self, lanes):
        self.ev = {lane: threading.Event() for lane in lanes}

    def set(self) -> None:
        for e in self.ev.values():
            e.set()


class Books:
    """The "download a book" page: files of Wikimedia Commons and films of FamilySearch, one book at a time per site
    (the two sites download side by side), into <out>/books/<book>/ (a PDF is laid out into pages there). The list is
    kept in <out>/app/books.json."""

    def __init__(self):
        self.items: dict[str, dict] = {}
        try:
            self.items = {b["id"]: b for b in json.loads(BOOKS_FILE.read_text(encoding="utf-8"))}
        except (OSError, ValueError, KeyError):
            pass
        for b in self.items.values():
            if b["status"] in ("running", "stopping"):
                b["status"] = "queued" if b["status"] == "running" else "stopped"
        for k, b in enumerate(sorted(self.items.values(), key=lambda b: b.get("created", 0))):
            b.setdefault("order", 100000 + k)
            if b["status"] == "error" and str(b.get("error")).startswith("FamilySearch просить зупинитися"):
                b.update(status="queued", error="")       # left so by a version before 2.8.1: goes on by itself now
            elif b["status"] == "error" and str(b.get("error")).startswith((
                    "FamilySearch не пускає: вхід", "FamilySearch віддав не знімок", "FamilySearch просить увійти")):
                b.setdefault("login", True)               # so too, when the session had ended: goes on with a new one (fs_keep)
        self.pace = F.FsPace(FS_PACE)
        # one download per site at a time; procs: the child of a download (only a PDF being laid out has one)
        self.procs: dict[str, subprocess.Popen | None] = {"fs": None, "wiki": None}
        self.listing: dict[str, dict] = {}       # file url -> file, of the links checked in this session
        self.films: dict[str, list] = {}         # film -> image ids, of the films checked in this session
        self.links: dict[tuple, dict | None] = {}   # FamilySearch link -> film; None: asked for during a wait, comes first after it
        try:
            self.cookie = FS_COOKIE.read_text(encoding="utf-8").strip()
        except OSError:
            self.cookie = ""
        self.wake = Wake(("fs", "wiki"))
        self.dls: dict = {}                      # book id -> (key, deque of (time, done)) for the time left
        for lane in ("fs", "wiki"):              # FamilySearch and Wikimedia are different sites: they download side by side
            threading.Thread(target=self.loop, args=(lane,), daemon=True).start()

    @staticmethod
    def lane(b: dict) -> str:
        return "fs" if b.get("kind") == "fs" else "wiki"

    def save(self) -> None:
        APP.mkdir(parents=True, exist_ok=True)
        tmp = BOOKS_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(list(self.items.values()), ensure_ascii=False), encoding="utf-8")
        replace(tmp, BOOKS_FILE)

    # FamilySearch session: the person signs in in their own browser and pastes the session here (fs_paste)

    def fs_state(self) -> str:
        return "in" if self.cookie else "out"

    def fs_keep(self, c: str) -> None:
        with LOCK:
            self.cookie = c
            for b in list(self.items.values()):
                if not b.get("login"):           # a new session: the frames refused to the old one are asked for again,
                    b.pop("known", None)
                elif b["status"] == "error":     # and the film that met the end of the old one goes on from there
                    b.update(status="queued", error="")
            self.save()
        write_private(FS_COOKIE, c)

    def fs_paste(self, text: str) -> None:
        """The session the person copied from their own browser: the value of the fssessionid cookie, or a whole
        Cookie header. It is checked with one request and kept like the session of the sign-in window."""
        t = text.strip().strip('"').strip()
        if t.lower().startswith("cookie:"):
            t = t[7:].strip()
        if t.lower().startswith("fssessionid") and "=" not in t:
            t = ""
        c = t if "=" in t else "fssessionid=" + t if t else ""
        if not re.fullmatch(r"[\x21-\x7e ]{32,20000}", c) or "fssessionid=" not in c:
            raise ValueError("Це не схоже на сесію FamilySearch. Скопіюйте значення рядка fssessionid цілком.")
        try:
            ok = self.pace.left() or F.fs_session_ok(c)
        except F.TooMany as e:                   # the site asks to wait and says nothing of the session: the first film will
            self.fs_wait(e, "session")
            ok = True
        except RuntimeError as e:                # no connection or an error of the site: says nothing of the session either
            raise ValueError(str(e)[:1].upper() + str(e)[1:] + ".") from e
        if not ok:
            raise ValueError("FamilySearch не прийняв цю сесію. Увійдіть на сайті ще раз і скопіюйте значення заново.")
        self.fs_keep(c)

    def fs_logout(self) -> None:
        self.cookie = ""
        try:
            FS_COOKIE.unlink()
        except OSError:
            pass
        shutil.rmtree(APP / "fs_window", ignore_errors=True)

    def fs_gone(self, e: Exception) -> bool:
        """A refusal that may mean the session has expired: when FamilySearch refuses it on an open film too, the
        secret is removed from the disk and the page shows "sign in" again (a 403 alone can be a closed film).
        -> True when it has, or may have: the site asked to wait instead of an answer."""
        c = self.cookie
        try:
            gone = not c or isinstance(e, F.LoggedOut) and self.fs_ask(lambda: F.fs_session_gone(c))
        except F.TooMany as x:
            self.fs_wait(x, "session")
            return True
        if gone:
            with LOCK:
                if self.cookie == c:             # not a session pasted while we were asking
                    self.fs_logout()
        return gone

    def fs_note(self, e: Exception, what: str) -> None:
        """The refusal goes to the log word for word. Only the last ones are kept."""
        p = self.pace
        line = json.dumps({"at": time.strftime("%Y-%m-%d %H:%M:%S %z"), "what": what, "requests": F.ASKED[0], "frames_since_last_wait": p.got,
                           "in_seconds": round(time.time() - p.began) if p.got else 0, "pause_factor": round(p.slow, 2),
                           **(getattr(e, "answer", None) or {"text": str(e)})}, ensure_ascii=False)
        try:
            write_private(FS_ANSWERS, "\n".join([x for x in file_tail(FS_ANSWERS, 49).splitlines() if x] + [line]) + "\n")
        except OSError:
            pass

    def fs_wait(self, e: F.TooMany, what: str = "") -> str:
        """FamilySearch asks to wait: from now on the whole queue of its films is silent. -> the text for the page."""
        if hasattr(e, "answer") or not self.pace.left():   # no answer: not asked, the wait has begun already (fs_ask)
            self.fs_note(e, what)
            F.ASKED[0] = 0
            self.pace.refused(e.wait)
            if self.pace.vain():
                with LOCK:
                    for b in self.todo("fs"):
                        b.update(status="stopped", error=self.fs_vain())
                    self.save()
        return self.fs_when()

    def fs_vain(self) -> str:
        """Why the program itself has stopped the films in line. Only such a stop has a text: one press and all of them go on (act)."""
        return (f"FamilySearch {F.FS_WAITS} разів поспіль просив зачекати й не дав жодного кадру. Перевірте, чи відкриваються знімки "
                "на сайті, і натисніть «Продовжити».")

    def fs_when(self) -> str:
        m = max(1, int(self.pace.left() + 59) // 60)       # how long is left, not the hour: in Docker the clock is in UTC
        return f"{F.TooMany()} Спробуйте через {m} хв." if m < 180 else f"{F.TooMany()} Спробуйте через {(m + 59) // 60} год."

    def check(self, kind: str, url: str) -> dict:
        """What is behind the pasted link, before anything is downloaded."""
        if not url.strip():
            raise ValueError("Вставте посилання.")
        try:
            if kind == "wiki":
                files = F.wiki_files(url)
                self.listing.update({f["url"]: f for f in files})
                return {"files": files}
            if not self.cookie:
                raise ValueError("Спершу увійдіть у FamilySearch (крок 1).")
            key = F.fs_film_id(url)
            film = self.links.get(key)
            if not film:
                if self.pace.left():                       # it asked to wait: nothing is asked until then
                    self.links[key] = None
                    raise ValueError(self.fs_when())
                film = self.links[key] = F.fs_film(*key, self.cookie)
            self.films[film["film"]] = film["frames"]
            return {"film": film["film"], "frames": len(film["frames"])}
        except F.TooMany as e:
            self.links[key] = None
            raise ValueError(self.fs_wait(e, key[1])) from e
        except F.Refused as e:
            self.fs_gone(e)
            raise ValueError(str(e)) from e
        except RuntimeError as e:
            raise ValueError(str(e)[:1].upper() + str(e)[1:] + ".") from e

    def put(self, b: dict) -> dict:
        old = self.items.get(b["id"])
        if old and old["status"] in ("running", "stopping"):
            return old
        if old:
            key = "frames" if b["kind"] == "fs" else "files"
            have = [x if key == "frames" else x["url"] for x in old.get(key) or []]
            new = [x for x in b[key] if (x if key == "frames" else x["url"]) not in have]
            if not new and any(j.get("book") == b["id"] for j in JOBS.jobs.values()):
                return old                    # this book is here already: nothing is downloaded twice
            if key == "files" and not any(f["pdf"] for f in b["files"]):
                b["files"] = list(old.get("files") or []) + new      # more files of the same series
                b["total"] = len(b["files"])
        b.update(status="queued", error="", done=0, queued=time.time(), created=(old or b).get("created", time.time()),
                 order=old["order"] if old else next_order(),
                 search_id=old.get("search_id", "") if old else active_search_id())
        b.pop("paused_by_switch", None)
        self.items[b["id"]] = b
        attach_book(b["id"], b["search_id"])
        return b

    def add_wiki(self, urls: list) -> list[str]:
        files = [self.listing[u] for u in urls if u in self.listing]
        if not files:
            raise ValueError("Позначте хоча б один файл.")
        with LOCK:
            images = [f for f in files if not f["pdf"]]
            for f in [f for f in files if f["pdf"]]:
                stem = Path(f["title"]).stem
                d = own_dir(BOOKS_DIR / book_folder(stem), active_search_id() == LATIN)
                self.put({"id": "b" + hashlib.sha1(str(d).encode("utf-8")).hexdigest()[:10], "kind": "wiki", "name": stem,
                          "dir": str(d), "files": [f], "total": f["size"], "unit": "mb", "stage": "download"})
            if images:
                stem = re.sub(r"[\s_-]*\d+$", "", Path(images[0]["title"]).stem) or Path(images[0]["title"]).stem
                d = own_dir(BOOKS_DIR / book_folder(stem), active_search_id() == LATIN)
                self.put({"id": "b" + hashlib.sha1(str(d).encode("utf-8")).hexdigest()[:10], "kind": "wiki", "name": stem,
                          "dir": str(d), "files": images, "total": len(images), "unit": "files", "stage": "download"})
            self.save()
        self.wake.set()
        return [f["title"] for f in files]

    def add_fs(self, film: str, first: int, last: int, risk: bool) -> None:
        frames = self.films.get(film)
        if not frames:
            raise ValueError("Спершу перевірте посилання на плівку.")
        if not risk:
            raise ValueError("Позначте, що ви розумієте ризик для свого акаунта.")
        SETTINGS.set("fs_risk", True)
        if not 1 <= first <= last <= len(frames):
            raise ValueError(f"Кадри мають бути в межах від 1 до {len(frames)}.")
        d = BOOKS_DIR / f"fs_{re.sub(r'[^0-9A-Za-z_-]', '_', film)}_{first}-{last}"
        d = own_dir(d, active_search_id() == LATIN)
        with LOCK:
            self.put({"id": "b" + hashlib.sha1(str(d).encode("utf-8")).hexdigest()[:10], "kind": "fs", "film": film, "first": first,
                      "name": f"Плівка {film}, кадри {first}-{last}", "dir": str(d), "frames": frames[first - 1:last],
                      "total": last - first + 1, "unit": "frames", "stage": "download"})
            self.pace.again()
            self.save()
        self.wake.set()

    def act(self, bid: str, action: str) -> None:
        with LOCK:
            b = self.items.get(bid)
            if not b:
                raise ValueError("Такого завантаження немає.")
            if action == "stop":
                b.pop("paused_by_switch", None)
                if b["status"] == "running":
                    b["status"] = "stopping"
                    pr = self.procs[self.lane(b)]
                    if pr:
                        threading.Thread(target=kill_tree, args=(pr,), daemon=True).start()
                elif b["status"] == "queued":
                    b["status"] = "stopped"
            elif action == "run":
                b.pop("paused_by_switch", None)
                own = lambda x: x["status"] == "stopped" and x.get("error")  # noqa: E731  (stopped by the program: fs_vain)
                if b["status"] not in ("running", "stopping"):
                    for x in [x for x in self.items.values() if x is b or own(b) and own(x)]:
                        x.update(status="queued", error="", queued=time.time())
                if self.lane(b) == "fs":
                    self.pace.again()
            elif action == "delete":
                if b["status"] in ("running", "stopping"):
                    raise ValueError("Спершу зупиніть завантаження.")
                del self.items[bid]
                d = Path(b["dir"]).resolve()
                if d.parent == BOOKS_DIR.resolve():
                    shutil.rmtree(d, ignore_errors=True)
            else:
                raise ValueError("Невідома дія.")
            self.save()
        self.wake.set()

    def run_one(self, b: dict) -> None:
        d = Path(b["dir"])
        stopped = lambda: b["status"] != "running"  # noqa: E731
        with LOCK:
            if self.items.get(b["id"]) is not b or b["status"] != "queued":
                return                                    # deleted or stopped in the meantime
            b.update(status="running", error="", stage="download")
            b.pop("login", None)
            lane = self.lane(b)
            self.save()

        def hold(pr: subprocess.Popen) -> None:           # a stop pressed while the child was being started kills it
            with LOCK:
                self.procs[lane] = pr
                if stopped():
                    threading.Thread(target=kill_tree, args=(pr,), daemon=True).start()
        try:
            d.mkdir(parents=True, exist_ok=True)
            if b["kind"] == "fs":
                closed_film = ("FamilySearch не пускає: вхід застарів або ця плівка відкрита не всім. Увійдіть ще раз; "
                               "якщо не допоможе, плівку можна дивитися лише в читальні FamilySearch.")
                # run: refused frames since the last one that came; ok: the last frame of this film that is on the disk
                # sure: how many of b["closed"] a check has confirmed
                # known: those found before a wait (429), not asked for again when the film goes on after it; only the first
                # one that no check has confirmed (doubt) is, once: the site may have refused for a while
                # c: the session of this pass: only the one a frame was refused to can prove that it is closed
                # off: stopped, signed out, or there is another session: the film is started again with it
                c = self.cookie
                off = lambda: stopped() or c != self.cookie  # noqa: E731
                known = list(b.get("known") or [])
                b["closed"], run, ok, sure = known[:], 0, "", min(b.get("firm") or 0, len(known))
                doubt = known[sure] if len(known) > sure else 0

                def check() -> None:                       # an expired session, a 429, no connection: stop here
                    try:
                        self.fs_ask(lambda: F.fs_probe(c, ok), off)
                    except F.TooMany:                      # says nothing about them: the next check after the wait will
                        raise
                    except Exception:                      # the frames refused since the last check may not be closed ones
                        del b["closed"][sure:]
                        raise
                for i, apid in enumerate(b["frames"]):
                    dst = d / f"{b['film']}_{b['first'] + i:05d}.jpg"
                    if stopped():
                        raise F.Stop
                    if dst.exists():
                        ok = apid
                    elif b["first"] + i not in known or b["first"] + i == doubt:
                        if off():
                            raise F.Stop
                        try:
                            self.fs_ask(lambda: F.fs_frame(apid, c, dst), off)
                            self.pace.came()
                            if b["first"] + i == doubt:    # it is open: those refused after it are asked for too
                                del known[sure:], b["closed"][sure:]
                            run, ok, sure = 0, apid, len(b["closed"])
                        except F.LoggedOut:
                            # a film may have closed frames among open ones (a lock in FamilySearch): when the site
                            # still gives a picture of this film that came before (`ok`; before any has come, when it
                            # still opens an open film), only this frame is closed, and the rest of the film goes on.
                            # This is tried on the 1st, 11th, 21st... refused frame of a run: the session may expire
                            # meanwhile, or the site may stop giving pictures. 20 refused frames before any open one:
                            # the film is closed whole.
                            run += 1
                            if not ok and i >= 19:         # this one and all before it; those known may be further on
                                b["closed"] = []           # not "skipped frames": the error speaks of the whole film
                                raise F.LoggedOut(closed_film)
                            if not self.cookie:
                                raise
                            if run % 10 == 1:
                                check()
                                sure = len(b["closed"]) + (b["first"] + i != doubt)
                            self.pace.came()
                            if b["first"] + i != doubt:
                                b["closed"].append(b["first"] + i)
                        b["done"] = i + 1
                        self.pace.pause(stopped)
                    b["done"] = i + 1
                if len(b["closed"]) > sure:                # the film ends in refused frames: closed, or expired meanwhile?
                    check()
                if b["closed"] and len(b["closed"]) == len(b["frames"]):
                    b["closed"] = []
                    raise F.LoggedOut(closed_film)
            else:
                for i, f in enumerate(b["files"]):
                    name = re.sub(r'[\\/:*?"<>|]', "_", f["title"]) or "file"
                    if len(name) > 90:                    # long titles pass the 260 characters of a Windows path
                        name = name[:80].rstrip(" .") + Path(name).suffix
                    dst = d / (f"book{i + 1}.pdf" if f["pdf"] else name)
                    if stopped():
                        raise F.Stop
                    if f["pdf"]:
                        if not (d / ".done").exists():
                            if not dst.exists():
                                F.download(f["url"], dst, lambda done, total: b.update(done=done, total=total or b["total"]), stopped)
                            if stopped():
                                raise F.Stop
                            b.update(stage="pdf", unit="pages", done=0, total=0)
                            convert_pdf(dst, d, None, hold)
                            dst.unlink()                   # the pages are there: the PDF itself is no longer needed
                    elif not dst.exists():
                        F.download(f["url"], dst, lambda done, total: None, stopped)
                        b["done"] = i + 1
                        F.nap(1, stopped)
            status, err = "done", ""
        except F.Stop:
            status, err = "queued" if b["status"] == "running" else "stopped", ""
        except F.TooMany as e:                             # the film keeps its place and goes on after the wait
            b["known"], b["firm"] = b["closed"][:], sure
            self.fs_wait(e, b["name"])
            status, err = ("stopped", self.fs_vain()) if self.pace.vain() else ("queued", "")
        except F.Refused as e:
            status, err = "error", str(e)
            self.fs_note(e, b["name"])
            # an answer of the site, not our verdict on a film closed whole: with a new session this film goes on (fs_keep). Of its
            # closed frames only the first is asked for again then, and when it is open now, the others too
            b["login"] = self.fs_gone(e) or hasattr(e, "answer")
            b["known"], b["firm"] = b["closed"][:sure], 0
            if self.cookie and c != self.cookie:           # a new session meanwhile: the film goes on with it at once
                status, err = "queued", ""
        except Exception as e:  # noqa: BLE001  (a broken connection has many names; the book must not stay "running")
            status, err = "error", str(getattr(e, "reason", e)) or type(e).__name__
        with LOCK:
            if b["status"] == "stopping":                 # a stop wins, also one pressed after the last file
                status, err = "stopped", ""
            if status == "done":                          # the scans are here: the search of this book takes its place
                try:
                    JOBS.add(b["dir"], order=b.get("order"), book=b["id"], search_id=b.get("search_id", ""))
                except Exception as e:  # noqa: BLE001
                    status, err = "error", str(e) or type(e).__name__
            b.update(status=status, error=err)
            if status not in ("queued", "stopped") and not b.get("login"):
                b.pop("known", None)
            self.procs[lane] = None
            self.dls.pop(b["id"], None)
            self.save()

    def fs_ask(self, call, stopped=lambda: False):
        """One request of the queue. It is not sent after a 429 to any other request (a new link, a new session). A lost
        connection (a laptop wakes up, the router restarts) is waited out for ten minutes."""
        for again in range(20, -1, -1):
            if self.pace.left():
                raise F.TooMany
            try:
                return call()
            except F.NoLink:
                if not again:
                    raise
                F.nap(30, stopped)

    def todo(self, lane: str) -> list[dict]:
        return sorted((b for b in list(self.items.values()) if b["status"] == "queued" and self.lane(b) == lane),
                      key=lambda b: b.get("order", 0))

    def fs_links(self) -> bool:
        """The films a person wanted to add during the wait are asked for before the films in line take the whole limit
        again (with none in line the person's own check is enough). -> False: the site asks to wait again, or
        nobody is signed in any more."""
        for key in [k for k, v in list(self.links.items()) if v is None and self.todo("fs")]:
            if not self.cookie:
                break
            try:
                self.links[key] = self.fs_ask(lambda: F.fs_film(*key, self.cookie))
                self.pace.pause(lambda: False)
            except F.TooMany as e:
                self.fs_wait(e, key[1])
                return False
            except Exception:  # noqa: BLE001  (the person's own check says what is wrong)
                del self.links[key]
        return bool(self.cookie)

    def loop(self, lane: str) -> None:
        while True:
            self.wake.ev[lane].wait(timeout=3)
            self.wake.ev[lane].clear()
            if lane == "fs" and (self.pace.left() or not self.cookie or not self.fs_links()):
                continue                                   # FamilySearch asked to wait, or nobody is signed in
            with LOCK:
                todo = self.todo(lane)
            if todo and todo[0]["id"] in self.items:
                try:
                    self.run_one(todo[0])
                except Exception as e:  # noqa: BLE001  (a full disk while saving: the book shows it, the thread lives)
                    with LOCK:
                        stop = todo[0]["status"] in ("stopping", "stopped")
                        todo[0].update(status="stopped" if stop else "error", error="" if stop else str(e) or type(e).__name__)
                        self.procs[lane] = None
                        self.dls.pop(todo[0]["id"], None)
                    time.sleep(3)
                self.wake.ev[lane].set()

    def entry(self, b: dict) -> dict:
        x = {k: b.get(k) for k in ("id", "kind", "name", "status", "error", "order")}
        d = {k: b.get(k) for k in ("stage", "unit", "done", "total")}
        if b.get("stage") == "pdf" and b["status"] != "done":
            d["done"], d["total"] = pdf_progress(Path(b["dir"]))
        # time left: the speed of the last two minutes; with the waits of FamilySearch it would be wrong many times over
        if b["status"] == "running" and d["total"] and not (self.lane(b) == "fs" and self.pace.slow > 1):
            now, key = time.time(), (d["stage"], d["unit"])
            k, dl = self.dls.get(b["id"], (None, None))
            if k != key or dl is None:
                dl = deque()
                self.dls[b["id"]] = (key, dl)
            if not dl or dl[-1][1] != d["done"] or now - dl[-1][0] >= 2:
                dl.append((now, d["done"] or 0))
            while now - dl[0][0] > 120:
                dl.popleft()
            t0, n0 = dl[0]
            if now - t0 >= 8 and (d["done"] or 0) > n0:
                d["eta_s"] = round((d["total"] - d["done"]) * (now - t0) / (d["done"] - n0))
        x.update(phase="download", download=d, path=b["dir"], skip=skipped(b), queries=wanted(b), can_clean=False,
                 closed=frame_ranges(b.get("closed")))
        if b["status"] == "queued" and self.lane(b) == "fs" and self.pace.left():
            x["rest"] = self.pace.until                   # every film in line says when the site is asked again
        return x


def frame_ranges(nums) -> str:
    """269, 270, 271, 272, 300 -> "269-272, 300": the closed frames of a film, as the page shows them."""
    out, nums = [], sorted(set(nums or []))
    for n in nums:
        if out and out[-1][1] == n - 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in out)


BOOKS: Books


# ---------------------------------------------------------------- one list

def origin(j: dict, frame: str) -> str:
    """Where the frame of a find is on the site it came from ('' = unknown): the FamilySearch film viewer at that image,
    the Wikimedia page of the file (a PDF at that page)."""
    stem = re.sub(r"_[LRF]$", "", str(frame))
    b = BOOKS.items.get(j.get("book") or "") or {}
    m = re.fullmatch(r"(\d{6,9})_(\d{1,5})", stem)
    if m and b.get("kind") in (None, "fs"):                   # also scans the person downloaded with the usual names
        return f"https://www.familysearch.org/search/film/{m.group(1)}?i={int(m.group(2)) - 1}"
    files = b.get("files") or []
    if b.get("kind") != "wiki" or not files:
        return ""
    page = lambda t: "https://commons.wikimedia.org/wiki/File:" + quote(t.replace(" ", "_"), safe=":/()")  # noqa: E731
    if files[0].get("pdf"):
        m = re.fullmatch(r"p(\d+)", stem)
        return page(files[0]["title"]) + (f"?page={int(m.group(1))}" if m else "")
    for f in files:
        if Path(re.sub(r'[\\/:*?"<>|]', "_", f["title"])).stem == stem:
            return page(f["title"])
    return ""


def can_clean(j: dict) -> bool:
    """This book's downloaded pages can be deleted without losing anything of its finds."""
    return bool(j.get("book") and j["status"] == "done" and not j.get("cut"))


def lean_apply(j: dict, force: bool = False) -> bool:
    """Space saving: the pages this program downloaded for a finished book are deleted. The search keeps its own cut
    copies (they show the finds and serve later surnames), so nothing of the results is lost. force: this one book,
    whatever the setting says."""
    if not ((force or SETTINGS.get("lean") is True) and can_clean(j)):
        return False
    src, panels = Path(j["pages"]), JOBS.dir(j) / "panels" / KEY
    try:
        if BOOKS_DIR.resolve() not in src.resolve().parents or not any(panels.iterdir()):
            return False
        for p in src.iterdir():
            if p.is_file():
                p.unlink()
    except OSError:
        return False
    j.update(pages=str(panels), cut=True)
    JOBS.cache.pop(j["id"], None)
    return True


def clean_book(iid: str) -> bool:
    with LOCK:
        j = JOBS.jobs.get(iid)
        if not j:
            raise ValueError("Такої книги немає.")
        ok = lean_apply(j, True)
        JOBS.save()
    return ok


def book_info(iid: str) -> dict:
    """One book for its own window: the surnames it is searched for and its history."""
    with LOCK:
        x = any_item(iid)
        e = JOBS.entry(x) if iid in JOBS.jobs else BOOKS.entry(x)
        return {"id": iid, "name": x["name"], "kind": e["kind"], "path": e["path"], "status": x["status"], "skip": e["skip"],
                "surnames": surnames(), "hold": [q for q in held() if q not in e["queries"]],
                "searched": list(x.get("searched") or []), "runs": list(x.get("runs") or [])[::-1], "can_clean": e["can_clean"]}


def lean_set(on: bool) -> None:
    SETTINGS.set("lean", bool(on))
    if on:
        with LOCK:
            for j in JOBS.jobs.values():
                lean_apply(j)
            JOBS.save()


def queue_state(active_only: bool = False) -> list[dict]:
    """Books being downloaded and books being searched, in the order they will run.
    active_only=True: only the books belonging to the currently selected search."""
    with LOCK:
        jobs = list(JOBS.jobs.values())
    for j in jobs:                                    # the counts of finds read files: outside the lock, entry() then
        JOBS.finds(j)                                 # takes them from the cache
    with LOCK:
        has_job = {j.get("book") for j in JOBS.jobs.values()}
        act_b = active_book_ids() if active_only else None
        out = [JOBS.entry(j) for j in JOBS.jobs.values()
               if not active_only or j["id"] in act_b or (j.get("book") and j["book"] in act_b)]
        out += [BOOKS.entry(b) for b in BOOKS.items.values()
                if b["id"] not in has_job and (not active_only or b["id"] in act_b)]
    out.sort(key=lambda x: x.get("order") or 0)
    return out


def home_busy_count(sid: str = "") -> int:
    """Running or queued items of the Home search, or of the Latin tab (for their badges in the sidebar)."""
    with LOCK:
        hb = set(books_of(sid))
        has_job = {j.get("book") for j in JOBS.jobs.values()}
        n = sum(1 for j in JOBS.jobs.values()
                if (j["id"] in hb or (j.get("book") and j["book"] in hb))
                and j["status"] in ("running", "stopping", "queued"))
        n += sum(1 for b in BOOKS.items.values()
                 if b["id"] not in has_job and b["id"] in hb
                 and b["status"] in ("running", "stopping", "queued"))
        return n


def item_act(iid: str, action: str) -> None:
    if action == "delete":
        with LOCK:
            j = JOBS.jobs.get(iid)
            bref = j.get("book") if j else ""
            owners = book_owners(iid, bref)
            cur = active_search_id()
            detach_book(iid, cur)
            if bref:
                detach_book(bref, cur)
            if any(o != cur for o in owners):
                JOBS.requery()
                return                               # still belongs to another saved search: keep its files
    (BOOKS if iid in BOOKS.items else JOBS).act(iid, action)
    if action == "delete":
        tidy_choices()


def reorder(ids: list[str]) -> None:
    """The new order of the list: the ids given go first, as given; the rest keep their order after them."""
    with LOCK:
        cur = [x["id"] for x in queue_state()]
        new = [i for i in dict.fromkeys(ids) if i in cur]
        new += [i for i in cur if i not in new]
        for k, i in enumerate(new):
            (JOBS.jobs.get(i) or BOOKS.items[i])["order"] = k + 1
        JOBS.save()
        BOOKS.save()
    JOBS.wake.set()
    BOOKS.wake.set()


def found(qs: list[str] | None = None, book_ids: set[str] | None = None) -> dict:
    """Finds of every surname over the given books (defaults to active search's surnames and books)."""
    out = {q: [0, 0] for q in (surnames() if qs is None else qs)}
    low = {q.lower(): q for q in out}
    bset = active_book_ids() if book_ids is None else book_ids
    with LOCK:                                        # only the list under the lock: the counts read files
        jobs = [j for j in JOBS.jobs.values() if j["id"] in bset or (j.get("book") and j["book"] in bset)]
    for j in jobs:
        for k, (a, b) in JOBS.finds(j)["by"].items():
            if k in low:
                out[low[k]][0] += a
                out[low[k]][1] += b
    return out


def searches_state() -> list[dict]:
    """Saved searches for the left sidebar, with total sure finds and paused indicator for each."""
    ss = saved_searches()
    if not ss:
        return []
    res = []
    sfs = [found(s["queries"], set(s["books"] or [])) for s in ss]  # before the lock: they read files
    with LOCK:
        has_job = {j.get("book") for j in JOBS.jobs.values()}
        for s, sf in zip(ss, sfs):
            sb = set(s["books"] or [])
            paused = any((j["id"] in sb or (j.get("book") and j["book"] in sb)) and j.get("paused_by_switch") and j["status"] in ("stopped", "stopping")
                         for j in JOBS.jobs.values()) or any(b["id"] not in has_job and b["id"] in sb and b.get("paused_by_switch") and b["status"] in ("stopped", "stopping")
                                                              for b in BOOKS.items.values())
            busy = sum(1 for j in JOBS.jobs.values() if (j["id"] in sb or (j.get("book") and j["book"] in sb))
                       and j["status"] in ("running", "stopping", "queued"))
            busy += sum(1 for b in BOOKS.items.values() if b["id"] not in has_job and b["id"] in sb
                        and b["status"] in ("running", "stopping", "queued"))
            own = search_own(s["id"])
            res.append({"id": s["id"], "title": s.get("title") or "",
                        "name": s.get("title") or (s["queries"][0] if s["queries"] else ""), "queries": s["queries"],
                        "sure": sum(v[0] for v in sf.values()), "paused": paused, "busy": busy,
                        "own": len(own[0]) + len(own[1])})
    return res


def finds_all(q: str | None = None, limit: int = 1000):
    """The finds over the active search's books: the counts per surname, or with q the lines of that surname, best first."""
    w = weights_of(active_search_id() == LATIN)
    if q is None:
        return {"id": "", "name": "", "queries": [{"q": k, "n2": v[0], "n5": v[1]} for k, v in found().items()],
                "thr5": float(w["threshold_5pct"]), "thr2": float(w["threshold_2pct"])}
    q = next((x for x in surnames() if x.lower() == q.lower()), q)
    act_b = active_book_ids()
    with LOCK:                                        # not the books this surname was taken off for
        jobs = [j for j in JOBS.jobs.values()
                if (j["id"] in act_b or (j.get("book") and j["book"] in act_b))
                and q.lower() in {x.lower() for x in j["queries"]}]
    rows = []
    for j in jobs:
        for r in JOBS.rows(j["id"], q, 400):
            r.update(job=j["id"], book=j["name"])
            rows.append(r)
    rows.sort(key=lambda r: -r["score"])
    return rows[:limit]


FINDS = OUT / "finds.csv"


def cell(v) -> str:
    """A cell that a spreadsheet must not run as a formula (a file name or a read line may begin with = + - @)."""
    v = str(v)
    return "'" + v if v[:1] in ("=", "+", "-", "@", "\t", "\r") else v


def page_files(j: dict) -> tuple[str, dict[str, str]]:
    """The folder of a book's page images, resolved, and their names (the key in lower case on Windows): one look at
    the folder instead of two resolve() and an is_file() for every line of the table. The full path, as JOBS.image()
    gives it, is os.path.join(folder, name)."""
    base = Path(j["pages"]) if j.get("cut") else JOBS.dir(j) / "panels" / KEY
    try:
        root = str(base.resolve())
        names = [e.name for e in os.scandir(base) if e.is_file()]
    except OSError:
        return "", {}
    return root, {(n.lower() if WIN else n): n for n in names if os.path.splitext(n)[1].lower() in IMG}


MARK_WORD = {"yes": "підтверджено", "no": "хибне"}


def export_all(must: bool = False) -> Path:
    """All finds above the lower threshold as one table (opens in Excel), with the person's marks and notes; rewritten
    after every finished book. A confirmed find and one with a note go in whatever their score, also when its surname
    has been taken off the list since. must: an error when the table could not be written (it is open in Excel)."""
    t0 = time.time()
    rows = []
    with LOCK:
        jobs = sorted(JOBS.jobs.values(), key=lambda j: j.get("order", 0))
    for j in jobs:
        marks = book_marks(j["id"])
        keep = {q: {k for k, m in ms.items() if m.get("status") == "yes" or m.get("note")} for q, ms in marks.items()}
        try:
            sm = JOBS.summary(j["id"], active_only=False)
        except (OSError, ValueError, KeyError, TypeError):
            if not any(keep.values()):
                continue
            sm = {"queries": []}
        root, pages = page_files(j)

        def page_path(name: str) -> str:
            page = "" if "/" in name or "\\" in name else pages.get(name.lower() if WIN else name, "")
            return os.path.join(root, page) if page else ""

        def said(q: str, key: str) -> list[str]:
            m = marks.get(q.lower(), {}).get(key, {})
            return [MARK_WORD.get(m.get("status", ""), ""), cell(m.get("note", ""))]
        for q in sm["queries"]:
            left = keep.get(q["q"].lower(), set())    # the ones that must go in and have not been met yet
            try:                                      # the lines are best first: read until the lower threshold
                with JOBS.rows_file(j, q["q"]).open(encoding="utf-8") as f:
                    for k, line in enumerate(f):
                        if k >= 1000 and not left:
                            break
                        r = json.loads(line)
                        key = r.get("mid") or r["image"] or r["frame"]
                        if (k >= 1000 or r["score"] < sm["thr5"]) and key not in left:
                            if not left:
                                break
                            continue
                        left.discard(key)
                        mark, note = said(q["q"], key)
                        lvl = ("упевнено" if mark == MARK_WORD["yes"] or r["score"] >= sm["thr2"] else
                               "можливо" if r["score"] >= sm["thr5"] else "слабко")
                        rows.append([cell(j["name"]), cell(q["q"]), lvl, f"{r['score']:.3f}", cell(r["frame"]),
                                     cell(r.get("text", "")), mark, note, page_path(str(r["image"] or ""))])
            except (OSError, ValueError):
                pass
        for q, left in keep.items():                  # a surname no longer searched for, a find gone after a new reading
            for key in sorted(left):
                image = key.split("#", 1)[0]
                frame = re.sub(r"_[LRF]$", "", os.path.splitext(image)[0])
                rows.append([cell(j["name"]), cell(q[:1].upper() + q[1:]), "", "", cell(frame), "", *said(q, key), page_path(image)])
    try:
        with _WRITE:
            OUT.mkdir(parents=True, exist_ok=True)
            tmp = FINDS.with_suffix(".tmp")
            with tmp.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f, delimiter=";")
                w.writerow(["Книга", "Прізвище", "Рівень", "Оцінка", "Кадр", "Прочитаний рядок", "Позначка", "Нотатка", "Файл сторінки"])
                w.writerows(rows)
            os.replace(tmp, FINDS)
            try:                                      # as old as its data: a mark set meanwhile is newer (export_if_stale)
                os.utime(FINDS, (t0, t0))
            except OSError:
                pass
    except OSError:                                   # the table is open in Excel: it is rewritten next time
        if must:
            raise ValueError("Таблиця відкрита в іншій програмі. Закрийте її там і натисніть ще раз.") from None
    return FINDS


# ---------------------------------------------------------------- agents (MCP)

PORT = 8770
MCP_LOG = False                                       # --mcp: one line per tool call on the console


def mcp_state() -> dict:
    tok = str(SETTINGS.get("mcp_token") or "")
    on = bool(SETTINGS.get("mcp") and tok)
    return {"on": on, "url": f"http://localhost:{PORT}/mcp/{tok}" if on else ""}


def mcp_set(on: bool) -> None:
    """Switching access on makes a new address: one given out earlier stops working for good when access is switched off."""
    if on and not mcp_state()["on"]:
        SETTINGS.set("mcp_token", secrets.token_urlsafe(18))
    SETTINGS.set("mcp", bool(on))


def mcp_howto(url: str) -> str:
    return (f"MCP: {url}\n"
            "How to connect:\n"
            f"  Claude Code, in a shell:  claude mcp add --scope user --transport http deephoard {url}\n"
            "  then start a new Claude session and ask, e.g.:\n"
            "    Use the deephoard MCP: search the surname Иванов in the metric books of <village>, <district>.\n"
            "  (the address works while DeepHoard runs; switching agent access off and on makes a new one)")


def _obj(props: dict, req: list | None = None) -> dict:
    return {"type": "object", "properties": props, "required": req or [], "additionalProperties": False}


_ID = {"type": "string", "description": "id of a list entry, from status"}
MCP_TOOLS = [
    {"name": "status", "description": "The whole picture: the surnames searched for, the list of books in the order they run "
     "(id, name, source, status, phase download/search, percent, frames, finds, seconds left, error), power level, "
     "whether FamilySearch is signed in and, after it asked to wait, when it will be asked again, whether the program is "
     "installed.", "inputSchema": _obj({})},
    {"name": "set_surnames", "description": "Replace the list of surnames searched for in every book. Cyrillic (Latin letters when "
     "status says tab = latin), one word each, as written in the books (e.g. masculine form; the feminine form is found by itself). Finished books are searched "
     "again for new surnames, unless `rerun_finished` is false: then the new surnames are taken off for the books "
     "already read (see skip_surnames).",
     "inputSchema": _obj({"surnames": {"type": "array", "items": {"type": "string"}}, "rerun_finished": {"type": "boolean"}}, ["surnames"])},
    {"name": "skip_surnames", "description": "Leave surnames of the list out for one book only (e.g. a family that never lived "
     "in that village). `skip` replaces that book's own list; an empty list searches it for every surname again. The parts "
     "of one FamilySearch film share it. status shows each book's `skip`.",
     "inputSchema": _obj({"id": _ID, "skip": {"type": "array", "items": {"type": "string"}}}, ["id", "skip"])},
    {"name": "hold_surnames", "description": "Put surnames of the list on hold (`hold` replaces the set; an empty list ends it): "
     "their finds stay, but books not yet read for them are no longer searched for them. Use it to start a new search "
     "with other surnames in other books without losing the earlier finds.",
     "inputSchema": _obj({"hold": {"type": "array", "items": {"type": "string"}}}, ["hold"])},
    {"name": "list_folder", "description": "Look into a folder of this computer to choose scans: its subfolders and how many "
     "images and PDFs it holds. Without `path`, the home folder.", "inputSchema": _obj({"path": {"type": "string"}})},
    {"name": "find_wikimedia", "description": "Search Wikimedia Commons for scanned books: files and categories whose name matches "
     "(e.g. an archive call number like 'ДАХеО 259-65-14', or a parish and a year). Returns links for list_wikimedia / add_wikimedia.",
     "inputSchema": _obj({"query": {"type": "string"}}, ["query"])},
    {"name": "list_wikimedia", "description": "The PDF and image files behind a Wikimedia link (a file page or a category), with sizes, "
     "before anything is downloaded.", "inputSchema": _obj({"url": {"type": "string"}}, ["url"])},
    {"name": "check_familysearch", "description": "How many frames a FamilySearch film has (film number or link). Needs the person "
     "to be signed in to FamilySearch in the program.", "inputSchema": _obj({"film": {"type": "string"}}, ["film"])},
    {"name": "add_folder", "description": "Add scans from this computer: a folder with images (jpg, png), a folder of such "
     "folders, or a folder with PDF books. Each becomes an entry at the end of the list.",
     "inputSchema": _obj({"path": {"type": "string"}}, ["path"])},
    {"name": "add_wikimedia", "description": "Add a book from Wikimedia Commons or Wikisource by its link (a file page, a "
     "category, or an index page). It is downloaded, then searched. With a category of many files, pass `titles` to take some.",
     "inputSchema": _obj({"url": {"type": "string"}, "titles": {"type": "array", "items": {"type": "string"}}}, ["url"])},
    {"name": "add_familysearch", "description": "Add frames of a FamilySearch film (film number or link). Works only after "
     "the person signed in to FamilySearch in the program and accepted there that automatic download can get their account "
     "blocked; an agent cannot do either for them. Downloads are slow on purpose; take the frame range you need.",
     "inputSchema": _obj({"film": {"type": "string"}, "first": {"type": "integer"}, "last": {"type": "integer"}}, ["film"])},
    {"name": "move", "description": "Change priority: put an entry at this place in the list (1 = runs first).",
     "inputSchema": _obj({"id": _ID, "position": {"type": "integer", "minimum": 1}}, ["id", "position"])},
    {"name": "stop", "description": "Stop an entry (it keeps what is done and can be resumed).", "inputSchema": _obj({"id": _ID}, ["id"])},
    {"name": "resume", "description": "Put a stopped or failed entry back in line.", "inputSchema": _obj({"id": _ID}, ["id"])},
    {"name": "remove", "description": "Take an entry off the list for good: its finds are erased, and for a book this program "
     "downloaded the downloaded pages too (scans the person added as a folder are never touched). Stop it first if it runs. "
     "Do this only when the person asked for it.", "inputSchema": _obj({"id": _ID}, ["id"])},
    {"name": "get_finds", "description": "The finds, best first: level (sure / maybe / weak), score, book, frame, the line as the "
     "model read it, the files of the line crop and of the whole page - open the images to verify, the reading is only "
     "a hint - and original_url, the frame on FamilySearch or Wikimedia ('' for scans from a folder). Each find also has "
     "`image` (its key for set_mark), `mark` (yes = the person or an agent confirmed it, no = false, '' = not checked) "
     "and `note`. With `id`, one book; without it, all books. Without `surname`, the counts per surname. "
     "A book that is still being read gives the finds so far.",
     "inputSchema": _obj({"id": _ID, "surname": {"type": "string"}, "limit": {"type": "integer", "minimum": 1, "maximum": 200}})},
    {"name": "set_mark", "description": "Record the verdict on a find after you looked at its image yourself: status yes "
     "(our person), no (not ours, a wrong reading), '' (not checked). `note` (up to 300 characters) is for everything else, "
     "e.g. 'unreadable', 'entered in the tree', who it is. Give only what changes: without `status` the status stays, "
     "without `note` the note stays. A new note replaces the old one: if the find has a note, keep its text "
     "and add yours. The same mark shows in the program, in get_finds and in finds.csv; a confirmed find counts as sure. "
     "Nothing is deleted. `id` is the book (the `id` of a find), `image` comes from get_finds.",
     "inputSchema": _obj({"id": _ID, "surname": {"type": "string"}, "image": {"type": "string"},
                          "status": {"type": "string", "enum": ["yes", "no", ""]}, "note": {"type": "string", "maxLength": 300}},
                         ["id", "surname", "image"])},
    {"name": "set_power", "description": "How much of the computer the search takes: auto (half while the person is at the "
     "computer, all when away), low, half, max, pause.",
     "inputSchema": _obj({"level": {"type": "string", "enum": ["auto", "low", "half", "max", "pause"]}}, ["level"])},
]
MCP_ABOUT = ("DeepHoard finds handwritten surnames in scanned pre-revolutionary registers (Russian-language Cyrillic "
             "handwriting). Usual work: set_surnames; choose books (list_folder, find_wikimedia, list_wikimedia, "
             "check_familysearch) and add them (add_folder / add_wikimedia / add_familysearch); order them with move; watch "
             "status; then get_finds and verify every find on the image yourself, and record what you saw with set_mark. "
             "A find is a candidate line, not a proven record. Signing in to FamilySearch and accepting its risk are done only "
             "by the person, in the program. Polish and Latin books have a tab of their own: the person opens it in the "
             "program, then the surnames, the added books and the finds are those of that tab (status: tab = latin; "
             "latin_ready says whether it can search here).")


def mcp_call(name: str, a: dict) -> object:
    if name == "status":
        q = []
        for k, x in enumerate(queue_state()):
            p = x.get("progress") or {}
            e = {"position": k + 1, "id": x["id"], "name": x["name"], "source": x["kind"], "status": x["status"],
                 "phase": x["phase"], "error": x.get("error") or "", "skip": x.get("skip") or []}
            if x["phase"] == "search":
                e.update(percent=p.get("pct"), frames=p.get("total"), frames_read=p.get("read"), finds_sure=x["finds"]["sure"],
                         finds_all=x["finds"]["all"], seconds_left=p.get("eta_s"))
            else:
                e["download"] = x["download"]
                if x.get("rest"):
                    e["familysearch_asks_to_wait_until"] = time.strftime("%Y-%m-%d %H:%M %z", time.localtime(x["rest"] + 59))
            q.append(e)
        inst = INSTALL.state()
        return {"tab": "latin" if active_search_id() == LATIN else "cyrillic", "latin_ready": LATIN_SETUP.ready(),
                "surnames": surnames(), "on_hold": held(), "version": VERSION, "list": q, "power": POWER.mode, "power_now": SP.level(),
                "familysearch": BOOKS.fs_state(), "familysearch_risk_accepted": SETTINGS.get("fs_risk") is True,
                "installed": bool(inst["ready"] and inst["have"]["e10"]), "finds_table": str(FINDS)}
    if name == "set_surnames":
        return {"surnames": set_surnames([str(x) for x in a["surnames"]], a.get("rerun_finished") is not False)}
    if name == "skip_surnames":
        return {"id": a["id"], "skip": set_skip(str(a["id"]), [str(x) for x in a.get("skip") or []])}
    if name == "hold_surnames":
        return {"on_hold": set_hold([str(x) for x in a.get("hold") or []])}
    if name == "list_folder":
        d = ls(str(a.get("path") or ""))
        return {"path": d["path"], "parent": d["parent"], "images": d["images"], "pdfs": d["pdfs"],
                "folders": [x["path"] for x in d["dirs"][:300]]}
    if name == "find_wikimedia":
        return {"results": F.wiki_search(str(a["query"]))}
    if name == "list_wikimedia":
        return {"files": [{"title": f["title"], "mb": round(f["size"] / 1e6, 1), "pdf": f["pdf"]}
                          for f in BOOKS.check("wiki", str(a["url"]))["files"]]}
    if name == "check_familysearch":
        return BOOKS.check("fs", str(a["film"]))
    if name == "remove":
        item_act(str(a["id"]), "delete")
        return {"ok": True}
    if name == "add_folder":
        return {"added": [{"id": j["id"], "name": j["name"], "status": j["status"]} for j in add_folder(str(a["path"]))]}
    if name == "add_wikimedia":
        files = BOOKS.check("wiki", str(a["url"]))["files"]
        want = {str(t) for t in (a.get("titles") or [])}
        if want:
            files = [f for f in files if f["title"] in want]
        elif len(files) > 20:
            return {"added": [], "note": "more than 20 files here: call again with `titles`", "titles": [f["title"] for f in files]}
        return {"added": BOOKS.add_wiki([f["url"] for f in files])}
    if name == "add_familysearch":
        if SETTINGS.get("fs_risk") is not True:
            raise ValueError("The person has not accepted the FamilySearch risk in the program yet (Add books - FamilySearch).")
        info = BOOKS.check("fs", str(a["film"]))
        first, last = int(a.get("first") or 1), int(a.get("last") or info["frames"])
        BOOKS.add_fs(info["film"], first, last, True)
        return {"film": info["film"], "frames_in_film": info["frames"], "first": first, "last": last}
    if name == "move":
        ids = [x["id"] for x in queue_state()]
        if a["id"] not in ids:
            raise ValueError("no such entry")
        ids.remove(a["id"])
        ids.insert(max(0, int(a["position"]) - 1), a["id"])
        reorder(ids)
        return {"order": ids}
    if name in ("stop", "resume"):
        item_act(str(a["id"]), "stop" if name == "stop" else "run")
        return {"ok": True}
    if name == "get_finds" and not a.get("id"):
        sm = finds_all()
        if not a.get("surname"):
            return {"surnames": [{"surname": q["q"], "sure": q["n2"], "sure_or_maybe": q["n5"]} for q in sm["queries"]]}
        rows = []
        for r in finds_all(str(a["surname"]), int(a.get("limit") or 30)):
            page = JOBS.image(r["job"], "panel", r["image"])
            rows.append({"level": "sure" if (r.get("mark_st") == "yes" or r["score"] >= sm["thr2"]) else "maybe" if r["score"] >= sm["thr5"] else "weak",
                         "score": round(r["score"], 3), "book": r["book"], "id": r["job"], "frame": r["frame"], "read_as": r["text"],
                         "crop_file": str(JOBS.dir(JOBS.jobs[r["job"]]) / r["crop"]) if r["crop"] else "", "page_file": str(page or ""),
                         "original_url": origin(JOBS.jobs[r["job"]], r["frame"]),
                         "image": r["key"], "mark": r.get("mark_st", ""), "note": r.get("note", "")})
        return {"surname": a["surname"], "finds": rows}
    if name == "get_finds":
        jid = str(a["id"])
        if jid not in JOBS.jobs:
            raise ValueError("no such book, or it is still being downloaded")
        try:
            sm = JOBS.summary(jid)
        except OSError:
            return {"note": "not searched yet", "surnames": []}
        if not a.get("surname"):
            return {"book": sm["name"], "surnames": [{"surname": q["q"], "sure": q["n2"], "sure_or_maybe": q["n5"]} for q in sm["queries"]]}
        d = JOBS.dir(JOBS.jobs[jid])
        rows = []
        for r in JOBS.rows(jid, str(a["surname"]), int(a.get("limit") or 30)):
            page = JOBS.image(jid, "panel", r["image"])
            rows.append({"rank": r["rank"], "level": "sure" if (r.get("mark_st") == "yes" or r["score"] >= sm["thr2"]) else "maybe" if r["score"] >= sm["thr5"] else "weak",
                         "score": round(r["score"], 3), "frame": r["frame"], "read_as": r["text"],
                         "crop_file": str(d / r["crop"]) if r["crop"] else "", "page_file": str(page or ""),
                         "original_url": origin(JOBS.jobs[jid], r["frame"]),
                         "image": r["key"], "mark": r.get("mark_st", ""), "note": r.get("note", "")})
        return {"book": sm["name"], "surname": a["surname"], "finds": rows}
    if name == "set_mark":
        jid, img, st, note = str(a["id"]), str(a["image"]), a.get("status"), a.get("note")
        if st not in (None, "", "yes", "no"):
            raise ValueError("status must be yes, no or ''")
        if st is None and note is None:
            raise ValueError("give `status`, `note` or both")
        if jid not in JOBS.jobs:
            raise ValueError("no such book")
        j = JOBS.jobs[jid]                            # also a surname taken off this book: get_finds still gives its finds
        names = [*j["queries"], *(j.get("searched") or []), *(j.get("tried") or [])]
        q = next((x for x in names if x.lower() == str(a["surname"]).lower()), "")
        if not q or not JOBS.has_find(jid, q, img):
            raise ValueError("no such find in this book: take `id`, `surname` and `image` from get_finds")
        res = set_mark(jid, q, img, st, note)
        return {"id": jid, "surname": q, "image": img, "mark": res["status"], "note": res["note"]}
    if name == "set_power":
        POWER.set(str(a["level"]))
        return {"power": POWER.mode}
    raise ValueError("unknown tool")


def mcp_handle(msg: dict) -> dict | None:
    mid, method = msg.get("id"), msg.get("method")
    if mid is None:                                   # a notification: nothing to answer
        return None
    ok = lambda r: {"jsonrpc": "2.0", "id": mid, "result": r}  # noqa: E731
    if not isinstance(msg.get("params") or {}, dict) or not isinstance((msg.get("params") or {}).get("arguments") or {}, dict):
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": "params and arguments must be objects"}}
    if method == "initialize":
        v = str((msg.get("params") or {}).get("protocolVersion") or "")
        return ok({"protocolVersion": v if v in ("2024-11-05", "2025-03-26", "2025-06-18") else "2025-06-18",
                   "capabilities": {"tools": {}}, "serverInfo": {"name": "deephoard", "version": VERSION}, "instructions": MCP_ABOUT})
    if method == "ping":
        return ok({})
    if method == "tools/list":
        return ok({"tools": MCP_TOOLS})
    if method == "tools/call":
        p = msg.get("params") or {}
        try:
            res, err = mcp_call(str(p.get("name")), dict(p.get("arguments") or {})), False
        except KeyError as e:
            res, err = {"error": f"missing argument: {e.args[0] if e.args else ''}"}, True
        except (ValueError, TypeError, OSError) as e:
            res, err = {"error": str(e) or type(e).__name__}, True
        if MCP_LOG:
            args = json.dumps(p.get("arguments") or {}, ensure_ascii=False)
            print(f"{time.strftime('%H:%M:%S')} mcp {p.get('name')} {args[:200]}"
                  + (f"  -> {res['error']}" if err else ""), flush=True)
        return ok({"content": [{"type": "text", "text": json.dumps(res, ensure_ascii=False)}], "isError": err})
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "method not found"}}


# ---------------------------------------------------------------- folders

JUNK = {"System Volume Information", "Recovery", "Documents and Settings", "PerfLogs", "Config.Msi", "Application Data",
        "Local Settings", "NetHood", "PrintHood", "SendTo", "Cookies", "Templates", "Recent", "AppData", "node_modules"}


def ls(path: str) -> dict:
    if not path:
        path = str(Path.home())
    if WIN and path == "/":
        drives = [f"{c}:\\" for c in string.ascii_uppercase if os.path.exists(f"{c}:\\")]
        return {"path": "", "parent": None, "dirs": [{"name": d, "path": d} for d in drives], "images": 0, "pdfs": 0, "home": str(Path.home())}
    p = Path(path).expanduser()
    if not p.is_dir():
        raise ValueError("Папку не знайдено: " + path)
    p = p.resolve()
    dirs, n, pdfs = [], 0, 0
    try:
        for e in os.scandir(p):
            try:
                if e.is_dir() and not e.name.startswith((".", "$")) and e.name not in JUNK:
                    dirs.append({"name": e.name, "path": e.path})
                elif e.name.lower().endswith(IMG):
                    n += 1
                elif e.name.lower().endswith(".pdf"):
                    pdfs += 1
            except OSError:
                continue
    except OSError as e:
        raise ValueError(f"Немає доступу до папки: {e.strerror or e}") from e
    dirs.sort(key=lambda d: d["name"].lower())
    parent = str(p.parent) if p.parent != p else ("/" if WIN else None)
    return {"path": str(p), "parent": parent, "dirs": dirs[:3000], "images": n, "pdfs": pdfs, "home": str(Path.home())}


# ---------------------------------------------------------------- the page

PAGE = Path(__file__).with_name("page.html")
_PK = ""
USED: set[str] = set()
NOTICE = ("<!doctype html><meta charset=utf-8><title>DeepHoard</title><body style='font:16px system-ui;margin:15vh auto;"
          "max-width:30em;text-align:center;color:#333'><p>Відкрийте DeepHoard з його ярлика.</p>"
          "<p>Open DeepHoard from its shortcut.</p><p>Open DeepHoard via de snelkoppeling.</p>")


def page_key() -> str:
    """The key of the page: a secret of this install (<out>/app/key, readable by its owner only). The window gets it as a
    cookie; without it nothing but the icon answers, so another user of the same computer cannot use the program."""
    global _PK
    if not _PK:
        f = APP / "key"
        try:
            _PK = f.read_text(encoding="utf-8").strip()
        except OSError:
            _PK = ""
        if not re.fullmatch(r"[\w-]{30,}", _PK):
            _PK = secrets.token_urlsafe(24)
            write_private(f, _PK)
    return _PK


def _sig(exp: str) -> str:
    return hmac.new(page_key().encode(), exp.encode(), "sha256").hexdigest()[:40]


def ticket() -> str:
    """A pass for one opening of the page within two minutes: the address of a window is seen by other users of the
    computer in the list of processes, so the key itself never goes there."""
    exp = str(int(time.time()) + 120)
    return exp + "." + _sig(exp)


def enter(k: str) -> bool:
    if hmac.compare_digest(k.encode(), page_key().encode()):       # the address printed on a computer without a screen
        return True
    exp, _, sig = k.partition(".")
    if not exp.isdigit() or int(exp) < time.time() or not hmac.compare_digest(sig.encode(), _sig(exp).encode()):
        return False
    with _WRITE:
        if k in USED:
            return False
        USED.add(k)
    return True
LINKS = {"contact": config.CONTACT, "github": "https://github.com/DenisGradov/DeepHoard",
         "changes": "https://github.com/DenisGradov/DeepHoard/blob/main/CHANGELOG.md",
         "fs": "https://www.familysearch.org/search/catalog",
         "bench": "https://github.com/DenisGradov/genealogy-agent-bench", "commons": "https://commons.wikimedia.org/",
         "fs_home": "https://www.familysearch.org/",
         "wiki": "https://uk.wikisource.org/wiki/Архів:Архіви"}


def open_thing(what: str) -> dict:
    """Open the author's Telegram, the repository or the folder of the reading model with the system's own programs.
    "credit:<n>": the page of the n-th person or project of the thanks (credits.json)."""
    if what.startswith("credit:"):
        c = credits()
        rows = list(c.get("people") or []) + list(c.get("projects") or [])
        url = str(rows[int(what[7:])].get("url") or "") if what[7:].isdigit() and int(what[7:]) < len(rows) else ""
        if not url.startswith("https://"):
            raise ValueError("unknown thing")
        if not HEADLESS:
            webbrowser.open(url)
        return {"url": url}
    if what in LINKS:
        if not HEADLESS:
            webbrowser.open(LINKS[what])
        return {"url": LINKS[what]}
    if what not in ("models", "books", "finds"):
        raise ValueError("unknown thing")
    d = export_all(must=True) if what == "finds" else config.E10 if what == "models" else BOOKS_DIR
    if what != "finds":
        d.mkdir(parents=True, exist_ok=True)
    if not HEADLESS:
        if WIN:
            os.startfile(str(d))  # noqa: S606
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(d)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return {"path": str(d)}


# ---------------------------------------------------------------- version, update, thanks

GITHUB = "https://github.com/DenisGradov/DeepHoard"
UPDATE_ZIP = GITHUB + "/archive/refs/heads/main.zip"            # what install.sh / install.ps1 take as well
UPDATE_VER = "https://raw.githubusercontent.com/DenisGradov/DeepHoard/main/deephoard/__init__.py"
UPDATE_LOG = "https://raw.githubusercontent.com/DenisGradov/DeepHoard/main/CHANGELOG.md"
LATE = ("start.bat", "install.ps1")        # Windows runs start.bat while the program works: replaced after the restart
KEEP_OUT = ("output", "models", "bin", "library", "films", "fs_index", "profiles")   # never written by an update
CREDITS = Path(__file__).with_name("credits.json")


def ver_key(v: str) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", v)[:4])


def ver_in(text: str) -> str:
    m = re.search(r"""^__version__\s*=\s*["']([0-9][0-9A-Za-z.-]{0,20})["']""", text, re.M)
    return m.group(1) if m else ""


def notes_of(text: str, version: str) -> dict:
    """What is new in this version, from CHANGELOG.md: the points under "## <version>", Ukrainian first, the ones
    after "### English" in English. Short plain lines for the page."""
    out: dict = {"uk": [], "en": []}
    text, lang = text.replace("\r\n", "\n"), "uk"
    m = re.search(r"^##[ \t]*v?" + re.escape(version) + r"[ \t]*$(.*?)(?=^##[ \t]|\Z)", text, re.M | re.S)
    for line in (m.group(1) if m else "").splitlines():
        if re.match(r"\s*###\s*english", line, re.I):
            lang = "en"
            continue
        b = re.match(r"\s*[-*]\s+(.+)", line)
        if b and len(out[lang]) < 8:
            out[lang].append(re.sub(r"[*`]", "", b.group(1)).strip()[:240])
    return out


def late_files() -> None:
    """After a restart that followed an update on Windows: the files that could not be replaced while they ran."""
    d = APP / "update" / "late"
    for name in LATE:
        try:
            if (d / name).is_file():
                shutil.copyfile(d / name, REPO / name)
                (d / name).unlink()
        except OSError:
            pass


class Updater:
    """The program's own update, only when the person presses the button: the same archive of the main branch the
    installer takes is laid over the program's files. Environments, models, books and finds are not touched. A copy
    made with git, or one in Docker, is not updated from here: the page says how."""

    def __init__(self):
        self.latest = ""                     # the version on GitHub, once asked
        self.notes: dict = {}                # what is new in it: {"uk": [...], "en": [...]}
        self.status = "idle"                 # idle / check / work / done / error
        self.error = ""
        self.lock = threading.Lock()

    @staticmethod
    def how() -> str:
        return "git" if (REPO / ".git").exists() else "docker" if os.environ.get("DEEPHOARD_DOCKER") else "zip"

    @staticmethod
    def source() -> str:
        return os.environ.get("DEEPHOARD_UPDATE_SOURCE") or UPDATE_ZIP      # a zip of the repository: a path or an address

    def state(self) -> dict:
        newer = bool(self.latest) and ver_key(self.latest) > ver_key(VERSION)
        return {"version": VERSION, "latest": self.latest, "newer": newer, "notes": self.notes if newer else {},
                "later": str(SETTINGS.get("update_later") or ""), "status": self.status, "error": self.error, "how": self.how()}

    def auto(self) -> None:
        """Once after the start and then once a day the program asks GitHub whether there is a newer version (one small
        request; nothing is installed). The page then offers it. DEEPHOARD_NO_UPDATE_CHECK=1 switches this off."""
        if os.environ.get("DEEPHOARD_NO_UPDATE_CHECK"):
            return
        time.sleep(8)
        while True:
            try:
                self.check(quiet=True)
            except Exception:
                pass
            time.sleep(24 * 3600)

    @staticmethod
    def get(url: str, dst: Path | None = None, limit: int = 300 << 20) -> bytes:
        if not url.lower().startswith("https://"):
            raise ValueError("Оновлення беремо лише з https-адреси.")
        config.https_setup()
        req = urllib.request.Request(url, headers={"User-Agent": f"DeepHoard/{VERSION}"})
        with urllib.request.urlopen(req, timeout=30) as r:
            if dst is None:
                return r.read(1 << 20)
            n = 0
            with dst.open("wb") as f:
                for chunk in iter(lambda: r.read(1 << 16), b""):
                    n += len(chunk)
                    if n > limit:
                        raise ValueError("Архів оновлення завеликий.")
                    f.write(chunk)
        return b""

    @staticmethod
    def root_of(z: zipfile.ZipFile) -> str:
        """The folder of the archive that holds the program ("DeepHoard-main/")."""
        names = set(z.namelist())
        for n in names:
            if n.count("/") == 1 and n.endswith("/start.py") and n[:-8] + "deephoard/app.py" in names:
                return n[:-8]
        raise ValueError("В архіві немає DeepHoard.")

    def check(self, quiet: bool = False) -> dict:
        """Ask GitHub which version is there and what is new in it. Nothing is installed. quiet: the program's own
        daily question, a failure of which is not shown."""
        with self.lock:
            self.status, self.error = "check", ""
            try:
                src, log = self.source(), ""
                if src != UPDATE_ZIP and Path(src).is_file():
                    with zipfile.ZipFile(src) as z:
                        text = z.read(self.root_of(z) + "deephoard/__init__.py").decode("utf-8", "replace")
                        if self.root_of(z) + "CHANGELOG.md" in z.namelist():
                            log = z.read(self.root_of(z) + "CHANGELOG.md").decode("utf-8", "replace")
                else:
                    text = self.get(UPDATE_VER).decode("utf-8", "replace")
                latest = ver_in(text) or "0"                                 # no number there: an older program
                if ver_key(latest) > ver_key(VERSION) and not log:
                    try:
                        log = self.get(UPDATE_LOG).decode("utf-8", "replace")
                    except (OSError, ValueError):
                        log = ""                                             # the offer goes without the list
                self.latest, self.notes, self.status = latest, notes_of(log, latest), "idle"
            except Exception as e:                     # the network and a broken archive fail in many ways
                self.status, self.error = ("idle", "") if quiet else ("error", str(getattr(e, "reason", e)) or type(e).__name__)
        return self.state()

    def apply(self) -> dict:
        """Download the archive and lay its files over the program. The old files of the program go to
        <out>/app/update/backup-<version>/ first. Then the page asks for a restart."""
        if self.how() == "git":
            raise ValueError("Ця копія зроблена через git: оновіть її командою git pull.")
        if self.how() == "docker":
            raise ValueError("Програма працює в Docker: оновіть образ (docker pull).")
        if INSTALL.status == "running":
            raise ValueError("Триває встановлення. Дочекайтеся його кінця.")
        if not self.lock.acquire(timeout=20):          # the program's own daily question may hold it for a moment
            raise ValueError("Оновлення вже триває.")
        work, put = APP / "update", []
        try:
            self.status, self.error = "work", ""
            shutil.rmtree(work / "new", ignore_errors=True)
            (work / "new").mkdir(parents=True, exist_ok=True)
            src, arc = self.source(), work / "src.zip"
            if Path(src).is_file():
                shutil.copyfile(src, arc)
            else:
                self.get(src, arc)
            with zipfile.ZipFile(arc) as z:
                root = self.root_of(z)
                new = ver_in(z.read(root + "deephoard/__init__.py").decode("utf-8", "replace"))
                if not new:
                    raise ValueError("В архіві немає номера версії.")
                if ver_key(new) <= ver_key(VERSION):
                    self.latest, self.status = new, "idle"
                    raise ValueError(f"У вас уже остання версія ({VERSION}).")
                files = []
                for i in z.infolist():
                    rel = i.filename[len(root):] if i.filename.startswith(root) else ""
                    parts = rel.split("/")
                    if not rel or i.is_dir() or (i.external_attr >> 16) & 0o170000 == 0o120000:      # folders, links
                        continue
                    if any(x in ("", ".", "..") or re.search(r'[\\:*?"<>|]', x) for x in parts) or len(rel) > 200:
                        raise ValueError("В архіві є файл з недозволеним ім'ям: " + rel[:80])
                    if parts[0] in KEEP_OUT or parts[0].startswith((".venv", ".git")) and parts[0] not in (".gitignore", ".gitattributes", ".github"):
                        continue
                    dst = work / "new" / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(i) as a, dst.open("wb") as b:
                        shutil.copyfileobj(a, b)
                    files.append((rel, (i.external_attr >> 16) & 0o777))
            back = work / f"backup-{safe_name(VERSION)}"
            shutil.rmtree(back, ignore_errors=True)
            reqs = {r: (REPO / r).read_bytes() if (REPO / r).exists() else b"" for r in ("requirements.txt", "requirements-rfdetr.txt")}
            for rel, _ in files:                          # what is about to be replaced is kept first
                if (REPO / rel).is_file():
                    (back / rel).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(REPO / rel, back / rel)
            for rel, mode in files:
                dst = REPO / rel
                if WIN and rel in LATE and dst.is_file() and dst.read_bytes() != (work / "new" / rel).read_bytes():
                    (work / "late").mkdir(parents=True, exist_ok=True)       # cmd is reading start.bat right now
                    shutil.copyfile(work / "new" / rel, work / "late" / rel)
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(dst.name + ".new")
                shutil.copyfile(work / "new" / rel, tmp)
                if mode & 0o111 and not WIN:
                    os.chmod(tmp, 0o755)
                put.append(rel)
                replace(tmp, dst)
            for r, venv in (("requirements.txt", ".venv-htr"), ("requirements-rfdetr.txt", ".venv-rfdetr")):
                if (REPO / r).exists() and (REPO / r).read_bytes() != reqs[r]:      # its packages changed: the page installs them
                    try:
                        (REPO / venv / ".installed").unlink()
                    except OSError:
                        pass
            shutil.rmtree(work / "new", ignore_errors=True)
            arc.unlink(missing_ok=True)
            self.latest, self.status = new, "done"
        except Exception as e:
            for rel in put:                               # a half-laid update: the old files go back
                try:
                    old = work / f"backup-{safe_name(VERSION)}" / rel
                    if old.is_file():
                        shutil.copyfile(old, REPO / rel)
                    else:
                        (REPO / rel).unlink(missing_ok=True)
                    (REPO / (rel + ".new")).unlink(missing_ok=True)
                except OSError:
                    pass
            shutil.rmtree(work / "late", ignore_errors=True)
            if self.status == "work":
                self.status, self.error = "error", str(getattr(e, "reason", e)) or type(e).__name__
            raise ValueError(str(getattr(e, "reason", e)) or type(e).__name__) from e
        finally:
            self.lock.release()
        return self.state()


UPDATE = Updater()


def credits() -> dict:
    try:
        return dict(json.loads(CREDITS.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        return {"people": [], "projects": []}


# ---------------------------------------------------------------- http

class Handler(BaseHTTPRequestHandler):
    server_version = "DeepHoard"

    def log_message(self, *args):  # quiet
        pass

    def send(self, code: int, body: bytes, ctype: str, cache: str = "no-store") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def js(self, obj, code: int = 200) -> None:
        self.send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def local(self) -> bool:
        """Only this machine's own browser: the Host must be a loopback name (stops DNS rebinding)."""
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
        return host in ("localhost", "127.0.0.1", "::1")

    def authed(self) -> bool:
        for part in (self.headers.get("Cookie") or "").split(";"):
            k, _, v = part.strip().partition("=")
            if k == f"dh{PORT}" and hmac.compare_digest(v.encode("utf-8", "replace"), page_key().encode()):
                return True
        return False

    def do_GET(self):
        if not self.local():
            return self.js({"error": "forbidden"}, 403)
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        home = u.path in ("/", "/index.html")
        if home and q.get("k") and enter(q["k"]):                # the window this program opened: it gets the key
            self.send_response(302)
            self.send_header("Location", "/")
            self.send_header("Set-Cookie", f"dh{PORT}={page_key()}; Path=/; HttpOnly; SameSite=Strict; Max-Age=31536000")
            self.send_header("Content-Length", "0")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return
        if u.path not in ("/logo.png", "/icon.png", "/api/ping") and not self.authed():
            if home:
                return self.send(200, NOTICE.encode("utf-8"), "text/html; charset=utf-8")
            return self.js({"error": "forbidden"}, 403)
        try:
            if home:
                return self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if u.path in ("/logo.png", "/icon.png"):
                return self.send(200, (PAGE.parent / u.path[1:]).read_bytes(), "image/png", "max-age=86400")
            if u.path == "/api/ping":
                return self.js({"app": "deephoard"})
            if u.path == "/api/state":
                return self.js({"install": INSTALL.state(), "device": DEVICE.state(), "queue": queue_state(active_only=True),
                                "queries": surnames(), "searches": searches_state(), "active_search": active_search_id(),
                                "home_busy": home_busy_count(), "latin": {**LATIN_SETUP.state(), "busy": home_busy_count(LATIN)}, "has_paused": has_paused_in_active(),
                                "busy_all": any(x["status"] in ("running", "stopping") for x in list(JOBS.jobs.values()) + list(BOOKS.items.values())),
                                "fs_rest": bool(BOOKS.pace.left() and BOOKS.todo("fs")),
                                "home_name": (home_queries() or [""])[0], "home_full": bool(home_queries() or home_books()),
                                "power": POWER.mode, "power_now": SP.level(),
                                "contact": config.CONTACT, "author": "Денис Градов", "fs": BOOKS.fs_state(),
                                "fs_risk": SETTINGS.get("fs_risk") is True, "lang": SETTINGS.get("lang", "uk"), "theme": SETTINGS.get("theme", "auto"), "found": found(), "intro": SETTINGS.get("intro") is True, "lean": SETTINGS.get("lean") is True,
                                "mcp": mcp_state(), "books_dir": str(BOOKS_DIR), "finds_file": str(FINDS),
                                "hold": held(), "folders": len(folders()), "update": UPDATE.state()})
            if u.path == "/api/book":
                return self.js(book_info(q.get("id", "")))
            if u.path == "/api/credits":
                return self.js(credits())
            if u.path == "/api/logs":
                return self.js({"text": logs_text()})
            if u.path == "/api/films":
                return self.js(films_info(q.get("path", "")))
            if u.path == "/api/ls":
                return self.js(ls(q.get("path", "")))
            if u.path == "/api/finds":
                return self.js({"rows": finds_all(q["q"])} if "q" in q else finds_all())
            if u.path == "/api/panels":
                return self.js(JOBS.panel_nav(q.get("job", ""), q.get("image", "")))
            if u.path == "/api/results":
                if q.get("job") not in JOBS.jobs:
                    return self.js({"error": "Такого пошуку немає."}, 404)
                if "q" in q:
                    return self.js({"rows": JOBS.rows(q["job"], q["q"])})
                return self.js(JOBS.summary(q["job"]))
            m = re.fullmatch(r"/img/(\w+)/(crop|panel)/(.+)", unquote(u.path))
            if m:
                p = JOBS.image(m.group(1), m.group(2), m.group(3))
                if p:
                    return self.send(200, p.read_bytes(), mimetypes.guess_type(p.name)[0] or "image/jpeg", "max-age=60")
            return self.js({"error": "not found"}, 404)
        except ValueError as e:
            return self.js({"error": str(e)}, 400)
        except Exception as e:  # noqa: BLE001  (the page shows it; the server goes on)
            return self.js({"error": f"{type(e).__name__}: {e}"}, 500)

    def mcp(self):
        """Agents: JSON-RPC of the Model Context Protocol on /mcp/<token>. Off until switched on in the program; the
        token in the address is the key; a browser page (it sends Origin) is refused."""
        tok = str(SETTINGS.get("mcp_token") or "")
        if (not self.local() or self.headers.get("Origin") or not SETTINGS.get("mcp") or not tok
                or not hmac.compare_digest(self.path[5:].encode("utf-8"), tok.encode("utf-8"))):
            return self.js({"error": "forbidden"}, 403)
        try:
            n = int(self.headers.get("Content-Length") or -1)
            if n < 0:
                return self.js({"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Content-Length is required"}}, 411)
            msg = json.loads(self.rfile.read(min(1 << 20, n)) or b"{}")
        except ValueError:
            return self.js({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}, 400)
        if isinstance(msg, list):
            out = [r for r in (mcp_handle(m) for m in msg if isinstance(m, dict)) if r]
        else:
            out = mcp_handle(msg) if isinstance(msg, dict) else None
        if not out:
            return self.send(202, b"", "application/json")
        return self.js(out)

    def do_POST(self):
        if self.path.startswith("/mcp/"):
            return self.mcp()
        # a custom header cannot be sent by another site's form or script without a CORS preflight, which is not answered
        if not self.local() or self.headers.get("X-DeepHoard") != "1" or not self.authed():
            return self.js({"error": "forbidden"}, 403)
        try:
            d = json.loads(self.rfile.read(min(1 << 20, int(self.headers.get("Content-Length") or 0))) or b"{}")
            if self.path == "/api/install":
                INSTALL.start(d.get("torch") if d.get("torch") in ("arc", "normal") else d.get("torch") is True)
                return self.js({"ok": True})
            if self.path == "/api/install/seen":
                INSTALL.notice = ""
                return self.js({"ok": True})
            if self.path == "/api/latin/install":
                LATIN_SETUP.start()
                return self.js({"ok": True})
            if self.path == "/api/add":
                return self.js({"jobs": [j["id"] for j in add_folder(str(d.get("path") or ""))]})
            if self.path == "/api/rescan":
                return self.js(rescan_folders())
            if self.path == "/api/queries":
                return self.js({"queries": set_surnames([str(x) for x in (d.get("queries") or [])], d.get("old") is not False)})
            if self.path == "/api/skip":
                return self.js({"skip": set_skip(str(d.get("id")), [str(x) for x in (d.get("skip") or [])])})
            if self.path == "/api/hold":
                return self.js({"hold": set_hold([str(x) for x in (d.get("hold") or [])])})
            if self.path == "/api/search/new":
                return self.js(start_new_search())
            if self.path == "/api/search/select":
                return self.js(select_search(str(d.get("id") or "")))
            if self.path == "/api/search/resume":
                return self.js(resume_active_search())
            if self.path == "/api/search/rename":
                return self.js(rename_search(str(d.get("id") or ""), str(d.get("title") or "")))
            if self.path == "/api/search/delete":
                return self.js(delete_search(str(d.get("id") or "")))
            if self.path == "/api/mark":
                return self.js(set_mark(str(d.get("job") or ""), str(d.get("q") or ""), str(d.get("image") or ""),
                                        d.get("status") if "status" in d else None,
                                        d.get("note") if "note" in d else None))
            if self.path == "/api/clean":
                return self.js({"ok": clean_book(str(d.get("id")))})
            if self.path == "/api/update/check":
                return self.js(UPDATE.check())
            if self.path == "/api/update/apply":
                return self.js(UPDATE.apply())
            if self.path == "/api/update/later":
                SETTINGS.set("update_later", str(d.get("version") or "")[:30])
                return self.js(UPDATE.state())
            if self.path == "/api/restart":
                self.js({"ok": True})
                return quit_app(restart=True)
            if self.path == "/api/item":
                item_act(str(d.get("id")), str(d.get("action")))
                return self.js({"ok": True})
            if self.path == "/api/order":
                reorder([str(x) for x in (d.get("ids") or [])])
                return self.js({"ok": True})
            if self.path == "/api/lang":
                if d.get("lang") not in ("uk", "en", "nl"):
                    raise ValueError("unknown language")
                SETTINGS.set("lang", d["lang"])
                return self.js({"ok": True})
            if self.path == "/api/theme":
                if d.get("theme") not in ("auto", "light", "dark"):
                    raise ValueError("unknown theme")
                SETTINGS.set("theme", d["theme"])
                return self.js({"ok": True})
            if self.path == "/api/intro":
                SETTINGS.set("intro", True)
                return self.js({"ok": True})
            if self.path == "/api/mcp":
                mcp_set(d.get("on") is True)
                return self.js(mcp_state())
            if self.path == "/api/quit":
                self.js({"ok": True})
                return quit_app()
            if self.path == "/api/book/check":
                return self.js(BOOKS.check(str(d.get("kind")), str(d.get("url") or "")))
            if self.path == "/api/book/add":
                if d.get("kind") == "wiki":
                    BOOKS.add_wiki([str(u) for u in (d.get("files") or [])][:500])
                else:
                    BOOKS.add_fs(str(d.get("film")), int(d.get("first") or 0), int(d.get("last") or 0), d.get("risk") is True)
                return self.js({"ok": True})
            if self.path == "/api/fs/paste":
                BOOKS.fs_paste(str(d.get("session") or ""))
                return self.js({"ok": True, "rest": BOOKS.pace.until if BOOKS.pace.left() else 0})
            if self.path == "/api/fs/logout":
                BOOKS.fs_logout()
                return self.js({"ok": True})
            if self.path == "/api/device":
                DEVICE.choose(str(d.get("choice")))
                return self.js({"ok": True})
            if self.path == "/api/open":
                return self.js(open_thing(str(d.get("what"))))
            if self.path == "/api/lean":
                lean_set(d.get("on") is True)
                return self.js({"ok": True})
            if self.path == "/api/origin":
                url = origin(JOBS.jobs[str(d.get("job"))], str(d.get("frame")))
                if not url:
                    raise ValueError("Для цього кадру немає посилання на оригінал.")
                if not HEADLESS:
                    webbrowser.open(url)
                return self.js({"url": url})
            if self.path == "/api/power":
                POWER.set(str(d.get("level")))
                return self.js({"level": POWER.mode})
            return self.js({"error": "not found"}, 404)
        except (ValueError, AttributeError, OSError, KeyError, TypeError) as e:
            return self.js({"error": str(e) or "bad request"}, 400)


def find_browser() -> str | None:
    """A Chromium-family browser, for a window without tabs and address bar (--app)."""
    if os.environ.get("DEEPHOARD_BROWSER"):
        return os.environ["DEEPHOARD_BROWSER"]
    if WIN:
        roots = [os.environ.get(k) for k in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")]
        rel = ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe",
               "BraveSoftware/Brave-Browser/Application/brave.exe", "Chromium/Application/chrome.exe")
        cands = [Path(r) / x for x in rel for r in roots if r]
    elif sys.platform == "darwin":
        names = ("Google Chrome", "Microsoft Edge", "Chromium", "Brave Browser")
        cands = [b / f"{n}.app/Contents/MacOS/{n}" for n in names for b in (Path("/Applications"), Path.home() / "Applications")]
    else:
        names = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "microsoft-edge", "brave-browser")
        cands = [Path(w) for w in (shutil.which(n) for n in names) if w]
    for c in cands:
        if c.exists():
            return str(c)
    return None


def open_window(url: str) -> subprocess.Popen | None:
    """The page in its own window with its own browser profile, so the process lives as long as the window."""
    exe = find_browser()
    prof = APP / "window"
    prof.mkdir(parents=True, exist_ok=True)
    # macOS: the system's own WebKit in a window (macwin.py). A Chromium window is not used there: closing it leaves
    # the browser running, so the program would never learn that the window is gone.
    if sys.platform == "darwin" and not os.environ.get("DEEPHOARD_BROWSER"):
        try:
            win = subprocess.Popen([INSTALL.uv(), "run", "--no-project", "--python", "3.12", "--with", "pywebview==6.2.1",
                                    str(Path(__file__).with_name("macwin.py")), url, str(prof)], cwd=str(REPO),
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            win.webkit = True
            return win
        except Exception:  # noqa: BLE001
            return None
    if not exe:
        return None
    try:
        return subprocess.Popen([exe, f"--app={url}", f"--user-data-dir={prof}", "--no-first-run", "--no-default-browser-check",
                                 "--disable-sync", "--disable-extensions", "--window-size=1180,860"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        return None


class Server(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"             # on Windows this option lets two programs listen on one port


_ONE = []


def single() -> bool:
    """True when this is the only copy that works with this folder of results (a lock on <out>/app/lock)."""
    try:
        APP.mkdir(parents=True, exist_ok=True)
        f = open(APP / "lock", "a+")
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        _ONE.append(f)
        return True
    except OSError:
        return False


def running_at(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/ping", timeout=1.5) as r:
            return json.loads(r.read()).get("app") == "deephoard"
    except Exception:  # noqa: BLE001
        return False


def show(base: str, app: bool, on_close=None) -> None:
    """Open the page: an app window when asked for and possible, else the default browser."""
    if HEADLESS:
        port = base.rsplit(":", 1)[-1].strip("/")
        url = base + "?k=" + page_key()
        if os.environ.get("DEEPHOARD_DOCKER"):
            print(f"DeepHoard працює. Відкрийте цю адресу у своєму браузері:\n    {url}\n"
                  "Адреса працює лише на цьому комп'ютері. З іншого комп'ютера: спершу SSH-тунель\n"
                  f"    ssh -L {port}:localhost:{port} <користувач>@<адреса сервера>\n"
                  "Адреса містить ключ доступу: не показуйте її іншим. Зупинити програму: Ctrl+C.", flush=True)
            return
        print("Це комп'ютер без екрана, тому вікно не відкривається. Програма працює і чекає на вас.\n"
              f"Відкрийте цю адресу у браузері на цьому ж комп'ютері:\n    {url}\n"
              "або зі свого комп'ютера: спершу SSH-тунель\n"
              f"    ssh -L {port}:localhost:{port} <користувач>@<адреса сервера>\n"
              "і потім та сама адреса у себе в браузері. Адреса містить ключ доступу: не показуйте її іншим.\n"
              "Зупинити програму: Ctrl+C.", flush=True)
        return
    global WINDOW
    url = base + "?k=" + ticket()
    win = open_window(url) if app else None
    if win is None:
        webbrowser.open(url)
        return
    WINDOW = win

    def wait():
        t = time.time()
        code = win.wait()
        if CLOSING:
            return
        fast = time.time() - t < 8
        if code != 0 and (fast or getattr(win, "webkit", False)):   # the window could not be made: the usual browser
            webbrowser.open(base + "?k=" + ticket())
        elif on_close and not fast:      # sooner = the browser handed the window to a process already open
            on_close()
    threading.Thread(target=wait, daemon=True).start()


HTTPD: ThreadingHTTPServer | None = None
WINDOW: subprocess.Popen | None = None     # the program's own window (open_window), while there is one
CLOSING = False
RESTART = False                            # after an update: the program starts itself again with the new files


def quit_app(restart: bool = False) -> None:
    global CLOSING, RESTART
    CLOSING = True
    RESTART = RESTART or restart
    if HTTPD is not None:
        threading.Thread(target=HTTPD.shutdown, daemon=True).start()


def relaunch(args: list[str]) -> None:
    """Start the program again, as it was started. Its own window is closed and the new copy opens a new one (a window
    left behind would no longer stop the program when closed); a page in the usual browser stays and loads itself anew."""
    own = WINDOW is not None and WINDOW.poll() is None
    stop_all()
    if own:
        try:
            if WIN:
                subprocess.run(["taskkill", "/PID", str(WINDOW.pid), "/T", "/F"], capture_output=True)
            else:
                WINDOW.terminate()
        except OSError:
            pass
    for f in _ONE:                                   # the lock of the folder of results: the new copy takes it
        try:
            f.close()
        except OSError:
            pass
    if not own and "--no-browser" not in args:
        args = args + ["--no-browser"]
    script = Path(sys.argv[0]).name
    cmd = [sys.executable, "-X", "utf8"] + ([str(REPO / "start.py")] if script == "start.py" else ["-m", "deephoard.app"]) + args
    time.sleep(1.0 if own else 0.3)
    if WIN:
        try:                                         # out of the job of the launcher (uv), which may end its children
            subprocess.Popen(cmd, cwd=str(REPO), creationflags=0x00000200 | 0x01000000)
        except OSError:
            subprocess.Popen(cmd, cwd=str(REPO), creationflags=0x00000200)
    else:
        os.chdir(REPO)
        os.execv(sys.executable, cmd)


def stop_all() -> None:
    for p in (JOBS.proc if "JOBS" in globals() else None, *(BOOKS.procs.values() if "BOOKS" in globals() else ()), INSTALL.proc,
              DEVICE.proc):
        if p is not None:
            kill_tree(p)
    if WINDOW is not None and WINDOW.poll() is None and getattr(WINDOW, "webkit", False):
        try:                             # the WebKit window is ours alone; a Chromium window closes with its person
            WINDOW.terminate()
        except OSError:
            pass


def main() -> None:
    global JOBS, BOOKS, HTTPD, POWER, PORT, MCP_LOG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--app", action="store_true", help="open the page in its own window (Edge / Chrome / Chromium, if there "
                    "is one); closing that window stops the program")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--mcp", action="store_true", help="switch agent access on and print its address (as the Agent tab does)")
    ap.add_argument("--install", action="store_true", help="install the environments and the models here in the terminal "
                    "and exit (for use without the page: python -m deephoard.search)")
    a = ap.parse_args()
    if a.install:
        INSTALL.echo = True
        INSTALL.work()
        sys.exit(0 if INSTALL.status == "done" else 1)
    if not single() or running_at(a.port):   # started twice: show the one that runs
        try:
            port = int((APP / "port").read_text().strip())
        except (OSError, ValueError):
            port = a.port
        for _ in range(40):                  # the first copy may still be starting
            if running_at(port):
                break
            time.sleep(0.5)
            try:
                port = int((APP / "port").read_text().strip())
            except (OSError, ValueError):
                pass
        if a.mcp:                            # the running copy holds the settings: only read its address
            tok = str(Settings().get("mcp_token") or "") if Settings().get("mcp") else ""
            if not tok:
                sys.exit(f"DeepHoard already runs on port {port}: switch agent access on in its Agent tab, or stop it")
            print(mcp_howto(f"http://localhost:{port}/mcp/{tok}"), flush=True)
        if not a.no_browser:
            show(f"http://localhost:{port}/", a.app)
        return
    httpd = None
    for port in range(a.port, a.port + 20):
        try:
            httpd = Server((os.environ.get("DEEPHOARD_BIND") or "127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    if httpd is None:
        sys.exit(f"no free port in {a.port}..{a.port + 19}")
    HTTPD = httpd
    PORT = httpd.server_address[1]
    try:
        (APP / "port").write_text(str(PORT))
    except OSError:
        pass
    POWER = Power()
    JOBS = Jobs()
    BOOKS = Books()
    if "intro" not in SETTINGS.data:                 # the first-run screens are not for someone who already has books
        SETTINGS.set("intro", bool(JOBS.jobs or BOOKS.items))
    if "queries" not in SETTINGS.data:               # a list made before the surnames became one for all books
        old: list[str] = []
        for j in JOBS.jobs.values():
            old += [q for q in j["queries"] if q.lower() not in {o.lower() for o in old} and not bad_query(q)]
        SETTINGS.set("queries", old)
    if "home_queries" not in SETTINGS.data:
        SETTINGS.set("home_queries", list(SETTINGS.get("queries") or []))
    migrate_search_books()
    for b in BOOKS.items.values():                   # a book downloaded before the two lists became one
        for j in JOBS.jobs.values():
            if not j.get("book") and Path(j["pages"]) == Path(b["dir"]):
                j.update(book=b["id"], name=b["name"])
    JOBS.requery()
    if SETTINGS.get("folders") is None:              # a copy from before 2.1: the folders of its books (not of single PDFs)
        SETTINGS.set("folders", list(dict.fromkeys(str(Path(j["pages"]).parent if Path(j["pages"]).name == "frames" else j["pages"])
                                                   for j in JOBS.jobs.values() if not j.get("book") and not j.get("pdf")))[-200:])
    threading.Thread(target=UPDATE.auto, daemon=True).start()
    threading.Timer(6, late_files).start()
    t = threading.Timer(20, export_if_stale)
    t.daemon = True
    t.start()
    atexit.register(stop_all)
    DEVICE.probe_async()
    url = f"http://localhost:{httpd.server_address[1]}/"
    page_key()
    print(f"DeepHoard: {url}\n(this window must stay open; Ctrl+C stops the program)", flush=True)
    if a.no_browser:
        print(f"open: {url}?k={page_key()}", flush=True)
    if a.mcp:
        MCP_LOG = True
        mcp_set(True)
        print(mcp_howto(mcp_state()["url"]), flush=True)
    if not a.no_browser:
        threading.Timer(0.6, show, args=(url, a.app, quit_app)).start()
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            try:
                signal.signal(getattr(signal, name), lambda *_: quit_app())
            except (OSError, ValueError):
                pass
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    globals()["CLOSING"] = True
    if RESTART:
        print("restarting", flush=True)
        httpd.server_close()
        relaunch(sys.argv[1:])
        return
    print("stopping", flush=True)


if __name__ == "__main__":
    main()
