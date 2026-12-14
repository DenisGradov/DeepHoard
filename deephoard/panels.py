"""Cut a film frame into the panels the search reads.

A frame with two pages side by side (wider than tall, the usual microfilm frame) becomes two half-page panels:
grayscale, CLAHE 2.5 / 8x8 on the whole frame, overlap int(0.045 * w), L = [0, w//2 + ov), R = [w//2 - ov, w),
resize to width 1600 (INTER_AREA shrinking, INTER_CUBIC enlarging), JPEG quality 82; written as <stem>_L.jpg and
<stem>_R.jpg.

A frame with one page (taller than wide: h > 1.1 * w, the usual page of an archive's PDF) is not cut: with the side
"auto" it becomes one whole-page panel <stem>_F.jpg, same enhancement and width.
"""
from __future__ import annotations

import os

SINGLE_RATIO = 1.1      # a frame taller than this times its width is one page


def _whole(f) -> bool:
    """Not an empty panel (a full disk left 0-byte panels behind). Only the size is looked at: opening every panel
    of a book on every run is slow (an antivirus scans each file), and make_frame no longer leaves half a panel."""
    try:
        return f.stat().st_size >= 4
    except OSError:
        return False


def panel_done(out_dir, stem: str) -> bool:
    """The frame has been cut already: its last panel is there, and none of its panels is broken
    (a broken one is deleted here, so that the frame is cut again)."""
    bad = False
    for side in ("L", "R", "F"):
        f = out_dir / f"{stem}_{side}.jpg"
        if f.exists() and not _whole(f):
            try:
                f.unlink()
            except OSError:
                pass
            bad = True
    if bad:
        return False
    return (out_dir / f"{stem}_R.jpg").exists() or (out_dir / f"{stem}_F.jpg").exists()


def make_frame(args):
    """args = (source frame path, output folder, sides) -> number of panels written.
    sides: ("L", "R") always cuts in two; ("auto",) cuts in two or keeps the whole page, by the frame's shape."""
    src, out_dir, sides = args
    import cv2
    import numpy as np
    # through numpy, not cv2.imread / imwrite: on Windows those fail on paths with non-ASCII letters (same pixels)
    try:
        img = cv2.imdecode(np.fromfile(str(src), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    except OSError:
        img = None
    if img is None:
        return 0
    h, w = img.shape[:2]
    enh = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(img)
    ov = int(w * 0.045)
    halves = {"L": enh[:, : w // 2 + ov], "R": enh[:, w // 2 - ov:], "F": enh}
    if tuple(sides) == ("auto",):
        sides = ("F",) if h > SINGLE_RATIO * w else ("L", "R")
    n = 0
    for side in sides:
        part = halves[side]
        scale = 1600 / part.shape[1]
        res = cv2.resize(part, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        ok, buf = cv2.imencode(".jpg", res, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if ok:
            tmp = out_dir / f"{src.stem}_{side}.part"       # written whole, then renamed: no half panel is left behind
            buf.tofile(str(tmp))
            try:
                os.replace(tmp, out_dir / f"{src.stem}_{side}.jpg")
            except PermissionError:     # Windows: the old panel is open (shown on the page): it stays as it is
                tmp.unlink(missing_ok=True)
                continue
            n += 1
    return n
