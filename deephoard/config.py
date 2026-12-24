"""Paths used by DeepHoard, in one place.

Every path has a default relative to the repository and can be overridden by an environment variable (and, for the
most common ones, by a command-line option of the entry point). Nothing here is read at import time except the
environment.

    DEEPHOARD_MODELS        folder with the two recognisers               default <repo>/models
    DEEPHOARD_CRNN          CTC reader checkpoint (best_model.pt)         default <models>/crnn_ctc_russian/best_model.pt
                            (the older name CRNN_CKPT is honoured too)
    DEEPHOARD_E10           fine-tuned TrOCR-style recogniser (folder)    default <models>/e10
    DEEPHOARD_E10_REPO      Hugging Face repository the browser app downloads e10 from on the first run
                            default none (e10 comes from the files listed in DEEPHOARD_DOWNLOADS)
    DEEPHOARD_DOWNLOADS     list of files the browser app downloads for e10 (made by pack_model.py)
                            default <repo>/data/downloads.json
    DEEPHOARD_RFDETR_CKPT   RF-DETR text-line checkpoint (.pth)           default: newest snapshot of
                            Kansallisarkisto/rfdetr-textline-textregion-detection-2xl in the Hugging Face cache
    DEEPHOARD_RFDETR_PYTHON python of the RF-DETR environment             default <repo>/.venv-rfdetr/(Scripts|bin)/python
    DEEPHOARD_PYTHON        python of the main environment (scan_all)     default: the running interpreter
    DEEPHOARD_OUT           search output (runs, reports, panels, boxes)  default <repo>/output
    DEEPHOARD_WEIGHTS       logistic weights and thresholds               default <repo>/data/weights_v3.json
    DEEPHOARD_BIND_PARAMS   record-binding parameters                     default <repo>/data/bind_params.json
    DEEPHOARD_PROFILES      per-surname profiles (<query>.json)           default <repo>/profiles
                            (the older name HTR_PROFILES is honoured too)
    DEEPHOARD_FS_INDEX      FamilySearch index files (<film>.jsonl ...)   default <repo>/fs_index
    DEEPHOARD_BOOKS         books.json (films with existing line boxes)   default <repo>/books.json
    DEEPHOARD_LIBRARY       downloaded films: films.json, films/<film>/   default <repo>/library
    DEEPHOARD_QUERIES       surnames of the whole-library scan            default <repo>/scan_queries.txt
    DEEPHOARD_SCOPE         surname -> film-title pieces for the scan     default <repo>/scan_scope.json
    DEEPHOARD_POWER_FILE    power level written by the scan panel         default <out>/scan_power.json
    DEEPHOARD_EXTRA_RUNS    more run folders for the panel and scan_all   default none (os.pathsep-separated)
    DEEPHOARD_GIVEN_NAMES   optional JSON list of given names, used only by --new-forms (lite set)
    DEEPHOARD_KRAKEN_PL     Kraken reader for --lang pl                   default <models>/kraken/McCATMuS_nfd_nofix_V1.mlmodel
    DEEPHOARD_VERIFIER_PL   recogniser (TrOCR folder) for --lang pl       default <models>/verifier-pl
    DEEPHOARD_WEIGHTS_PL    logistic weights and thresholds for pl        default <repo>/data/weights_pl.json
    DEEPHOARD_DEVICE        compute device: gpu / cuda / mps / xpu / cpu           default gpu (CUDA, else Apple MPS, else
                            Intel Arc = xpu; never the CPU unless asked for: see deephoard/device.py)
    DEEPHOARD_NO_CUDA_GRAPH 1 = the keyword Viterbi steps one by one on CUDA  default: one step recorded as a CUDA
                            instead of replaying a recorded CUDA graph        graph and replayed (deephoard/ctc.py)
"""
from __future__ import annotations

import glob
import os
import ssl
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _p(env: str, default: Path, *alt_env: str) -> Path:
    for name in (env, *alt_env):
        v = os.environ.get(name)
        if v:
            return Path(v).expanduser()
    return default


def _venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


MODELS = _p("DEEPHOARD_MODELS", REPO / "models")
CRNN_CKPT = _p("DEEPHOARD_CRNN", MODELS / "crnn_ctc_russian" / "best_model.pt", "CRNN_CKPT")
E10 = _p("DEEPHOARD_E10", MODELS / "e10")
E10_REPO = (os.environ.get("DEEPHOARD_E10_REPO") or "").strip()
CONTACT = "https://t.me/Stenford"      # where to ask the author for the e10 weights
DOWNLOADS = _p("DEEPHOARD_DOWNLOADS", REPO / "data" / "downloads.json")
RFDETR_PYTHON = _p("DEEPHOARD_RFDETR_PYTHON", _venv_python(REPO / ".venv-rfdetr"))
PYTHON = _p("DEEPHOARD_PYTHON", Path(sys.executable))
OUT = _p("DEEPHOARD_OUT", REPO / "output")
WEIGHTS = _p("DEEPHOARD_WEIGHTS", REPO / "data" / "weights_v3.json")
BIND_PARAMS = _p("DEEPHOARD_BIND_PARAMS", REPO / "data" / "bind_params.json")
PROFILES = _p("DEEPHOARD_PROFILES", REPO / "profiles", "HTR_PROFILES")
FS_INDEX = _p("DEEPHOARD_FS_INDEX", REPO / "fs_index")
BOOKS = _p("DEEPHOARD_BOOKS", REPO / "books.json")
LIBRARY = _p("DEEPHOARD_LIBRARY", REPO / "library")
QUERIES = _p("DEEPHOARD_QUERIES", REPO / "scan_queries.txt")
SCOPE = _p("DEEPHOARD_SCOPE", REPO / "scan_scope.json")
POWER_FILE = _p("DEEPHOARD_POWER_FILE", OUT / "scan_power.json")
GIVEN_NAMES = _p("DEEPHOARD_GIVEN_NAMES", REPO / "data" / "given_names.json")
EXTRA_RUNS = [Path(x).expanduser() for x in os.environ.get("DEEPHOARD_EXTRA_RUNS", "").split(os.pathsep) if x.strip()]

KRAKEN_PL = _p("DEEPHOARD_KRAKEN_PL", MODELS / "kraken" / "McCATMuS_nfd_nofix_V1.mlmodel")
VERIFIER_PL = _p("DEEPHOARD_VERIFIER_PL", MODELS / "verifier-pl")
WEIGHTS_PL = _p("DEEPHOARD_WEIGHTS_PL", REPO / "data" / "weights_pl.json")

DEVICE = (os.environ.get("DEEPHOARD_DEVICE") or "gpu").strip().lower()
CUDA_GRAPH = (os.environ.get("DEEPHOARD_NO_CUDA_GRAPH") or "").strip() in ("", "0")

RFDETR_REPO = "models--Kansallisarkisto--rfdetr-textline-textregion-detection-2xl"


def rfdetr_ckpt() -> Path | None:
    """The RF-DETR checkpoint: DEEPHOARD_RFDETR_CKPT, else the newest snapshot in the Hugging Face cache."""
    v = os.environ.get("DEEPHOARD_RFDETR_CKPT")
    if v:
        return Path(v).expanduser()
    if os.environ.get("HF_HUB_CACHE"):
        hub = Path(os.environ["HF_HUB_CACHE"])
    else:
        hub = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface") / "hub"
    found = sorted(glob.glob(str(hub / RFDETR_REPO / "snapshots" / "*" / "checkpoint_best_total.pth")))
    return Path(found[-1]) if found else None


def https_context() -> ssl.SSLContext:
    """Certificates of the system plus the certifi list of the program's own environment, when it is installed.
    Python on Windows sees only the roots Windows has already fetched: on a fresh Windows 10 a download from GitHub
    then fails at once with a certificate error, while a browser opens the same link."""
    ctx = ssl.create_default_context()
    for pat in ("Lib/site-packages/certifi/cacert.pem", "lib/python*/site-packages/certifi/cacert.pem"):
        for venv in (".venv-htr", ".venv-rfdetr"):
            for pem in glob.glob(str(REPO / venv / pat)):
                try:
                    ctx.load_verify_locations(pem)
                    return ctx
                except (OSError, ssl.SSLError):
                    pass
    return ctx


def https_setup() -> None:
    """Every urllib.request.urlopen of the program checks certificates by https_context(). Cheap: call before a download."""
    urllib.request.install_opener(urllib.request.build_opener(urllib.request.HTTPSHandler(context=https_context())))
