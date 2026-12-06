#!/usr/bin/env python3
"""A PDF of scanned pages -> one JPEG per page, for the search.

    python -m deephoard.pdf2img <book.pdf> <output folder>

A page that is nothing but one upright JPEG scan is copied out as it is (no quality loss, fast); any other page is
rendered at 300 dpi (or the finer resolution of its scan), long side at most 5000 px, JPEG quality 90.
Writes pages.json ({"pages": N}) first, then p00001.jpg ..., then the empty file .done; run again to go on from
where it stopped. Needs PyMuPDF (requirements.txt).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

DPI = 300
MAX_SIDE = 5000


def single_jpeg(doc, page) -> bytes | None:
    """The embedded JPEG of a page that is nothing but one upright JPEG, else None."""
    if page.rotation:
        return None
    ims = page.get_images(full=True)
    if len(ims) != 1:
        return None
    xref, smask = ims[0][0], ims[0][1]
    if smask or ims[0][8] != "DCTDecode":
        return None
    rects = page.get_image_rects(xref, transform=True)
    if len(rects) != 1:
        return None
    m = rects[0][1]
    if m.b or m.c or m.a <= 0 or m.d <= 0:               # flipped or rotated placement
        return None
    if page.get_text("text").strip() or page.get_drawings():   # a text layer or marks drawn over the scan
        return None
    info = doc.extract_image(xref)
    if info.get("ext") not in ("jpeg", "jpg") or info.get("colorspace") not in (1, 3):
        return None
    return info["image"]


def render(pymupdf, page) -> bytes:
    pr = page.rect
    native = DPI / 72
    for im in page.get_images(full=True):
        for r in page.get_image_rects(im[0]):
            if r.width > 0:
                native = max(native, im[2] / r.width)
    zoom = min(native, MAX_SIDE / max(pr.width, pr.height))
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csRGB, alpha=False)
    return pix.tobytes("jpeg", jpg_quality=90)


def main(argv=None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        sys.exit(__doc__)
    import pymupdf
    pdf, out = Path(args[0]), Path(args[1])
    out.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(pdf)
    n = doc.page_count
    (out / "pages.json").write_text(json.dumps({"pages": n, "pdf": pdf.name}), encoding="utf-8")
    for i in range(n):
        dst = out / f"p{i + 1:05d}.jpg"
        if dst.exists():
            continue
        try:                           # one broken page must not lose the book
            page = doc[i]
            try:
                data = single_jpeg(doc, page)
            except Exception as e:  # noqa: BLE001
                print(f"page {i + 1}: {type(e).__name__}: {e}; rendered instead", flush=True)
                data = None
            data = data or render(pymupdf, page)
        except Exception as e:  # noqa: BLE001
            print(f"page {i + 1}: {type(e).__name__}: {e}; skipped", flush=True)
            continue
        tmp = dst.with_suffix(".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, dst)
        if (i + 1) % 20 == 0 or i + 1 == n:
            print(f"{i + 1} / {n}", flush=True)
    (out / ".done").touch()


if __name__ == "__main__":
    main()
