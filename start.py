#!/usr/bin/env python3
"""Start DeepHoard in the browser (deephoard/app.py). Any Python 3.9+ will do: the page installs the rest itself.

    python start.py [--port 8770] [--no-browser]
Or double-click start.bat (Windows), start.command (macOS) or start.sh (Linux).
"""
import os
import sys

if sys.version_info < (3, 9):
    sys.exit("DeepHoard needs Python 3.9 or newer: https://www.python.org/downloads/")
here = os.path.dirname(os.path.abspath(__file__))
os.chdir(here)
sys.path.insert(0, here)
for stream in (sys.stdout, sys.stderr):      # Cyrillic messages on a Windows console
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

from deephoard.app import main  # noqa: E402

main()
