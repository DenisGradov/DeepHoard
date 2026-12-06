"""The page of DeepHoard in a window of its own on macOS: the system's WebKit, through pywebview. app.py starts it
with uv (`uv run --with pywebview`); the process lives as long as the window.

    python macwin.py <url> <folder for the window's own data>
"""
import sys
from pathlib import Path

import webview

try:        # the Dock and the menu bar show DeepHoard and its icon, not "Python"
    from AppKit import NSApplication, NSImage
    from Foundation import NSBundle

    info = NSBundle.mainBundle().localizedInfoDictionary() or NSBundle.mainBundle().infoDictionary()
    if info is not None:
        info["CFBundleName"] = "DeepHoard"
    icon = NSImage.alloc().initWithContentsOfFile_(str(Path(__file__).with_name("icon.png")))
    if icon is not None:
        NSApplication.sharedApplication().setApplicationIconImage_(icon)
except Exception:  # noqa: BLE001
    pass

webview.create_window("DeepHoard", sys.argv[1], width=1180, height=860, min_size=(900, 600))
webview.start(private_mode=False, storage_path=sys.argv[2])     # the page keeps its place between starts
