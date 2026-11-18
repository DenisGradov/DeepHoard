"""Cut a whole film frame (two pages side by side) into the two half-page panels the search reads:
grayscale, CLAHE 2.5 / 8x8 on the whole frame, overlap int(0.045 * w), L = [0, w//2 + ov), R = [w//2 - ov, w),
resize to width 1600 (INTER_AREA shrinking, INTER_CUBIC enlarging), JPEG quality 82; written as <stem>_L.jpg and
<stem>_R.jpg.
"""
from __future__ import annotations


def make_frame(args):
    """args = (source frame path, output folder, sides such as ("L", "R")) -> number of panels written."""
    src, out_dir, sides = args
    import cv2
    img = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0
    h, w = img.shape[:2]
    enh = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(img)
    ov = int(w * 0.045)
    halves = {"L": enh[:, : w // 2 + ov], "R": enh[:, w // 2 - ov:]}
    n = 0
    for side in sides:
        part = halves[side]
        scale = 1600 / part.shape[1]
        res = cv2.resize(part, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        cv2.imwrite(str(out_dir / f"{src.stem}_{side}.jpg"), res, [cv2.IMWRITE_JPEG_QUALITY, 82])
        n += 1
    return n
