#!/usr/bin/env python3
"""Python reference for the parity test of web/app/seg (frame -> panels -> line boxes).

Everything is written into $DEEPHOARD_WEB_FIXTURES/seg, never into the repository (real scans).

    # 1. panels: in the main environment (cv2 of the program); copies the frames, writes the panels as the program
    #    writes them (deephoard.panels.make_frame: JPEG quality 82) and the same panels before the JPEG step (PNG)
    <main python> make_fixtures.py panels <frame> [<frame> ...]

    # 2. boxes: the real line detection (deephoard/segment_rfdetr.py, torch, fp32) on both panel sets
    <rfdetr python> make_fixtures.py boxes

    # 3. debug: per JPEG panel, the intermediate data of the same path (nafrec predict_masks): the 768 px input image
    #    after nafrec's antialiased resize, the kept detections, and the boolean line masks (np.packbits), so that the
    #    JS post-processing can be checked alone, on exactly the masks torch made
    <rfdetr python> make_fixtures.py debug

Layout of the fixture folder:
    frames/<frame file>             copies of the source frames
    panels_png/<stem>_<side>.png    panel before the JPEG step (grayscale, CLAHE, width 1600)
    panels_jpg/<stem>_<side>.jpg    panel as the program writes it (same pixels, JPEG quality 82)
    boxes_jpg.jsonl, boxes_png.jsonl   segment_rfdetr.py output on each panel set
    debug/<panel>.json, debug/<panel>.masks.bin, debug/<panel>_pre.png
    manifest.json                   {"frames": [{"file", "panels": [names]}]}
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
FIX = Path(os.environ.get("DEEPHOARD_WEB_FIXTURES") or sys.exit("set DEEPHOARD_WEB_FIXTURES")) / "seg"


def panels(frames):
    import cv2
    import numpy as np
    sys.path.insert(0, str(REPO))
    from deephoard.panels import SINGLE_RATIO, make_frame
    for d in ("frames", "panels_png", "panels_jpg"):
        (FIX / d).mkdir(parents=True, exist_ok=True)
    man = {"frames": [], "cv2": cv2.__version__}
    for f in map(Path, frames):
        dst = FIX / "frames" / f.name
        shutil.copyfile(f, dst)
        n = make_frame((dst, FIX / "panels_jpg", ("auto",)))
        # the same steps as make_frame up to the resize, kept as PNG (lossless)
        img = cv2.imdecode(np.fromfile(str(dst), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        h, w = img.shape[:2]
        enh = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(img)
        ov = int(w * 0.045)
        halves = {"L": enh[:, : w // 2 + ov], "R": enh[:, w // 2 - ov:], "F": enh}
        sides = ("F",) if h > SINGLE_RATIO * w else ("L", "R")
        names = []
        for side in sides:
            part = halves[side]
            scale = 1600 / part.shape[1]
            res = cv2.resize(part, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
            ok, buf = cv2.imencode(".png", res)
            buf.tofile(str(FIX / "panels_png" / f"{dst.stem}_{side}.png"))
            # the program's JPEG must be this array encoded: check, so the PNG is the true pre-JPEG panel
            ok, jb = cv2.imencode(".jpg", res, [cv2.IMWRITE_JPEG_QUALITY, 82])
            same = jb.tobytes() == (FIX / "panels_jpg" / f"{dst.stem}_{side}.jpg").read_bytes()
            names.append(f"{dst.stem}_{side}")
            print(f.name, side, res.shape, "jpeg identical" if same else "JPEG DIFFERS", flush=True)
        assert n == len(sides)
        man["frames"].append({"file": f.name, "shape": [h, w], "panels": names})
    (FIX / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")


def boxes():
    for kind in ("jpg", "png"):
        out = FIX / f"boxes_{kind}.jsonl"
        if out.exists():
            out.unlink()
        subprocess.run([sys.executable, "-X", "utf8", str(REPO / "deephoard" / "segment_rfdetr.py"),
                        "--pages", str(FIX / f"panels_{kind}"), "--out", str(out)], check=True)


def debug():
    import numpy as np
    import torch
    from nafrec.image_processing import load_with_torchvision, preprocess_resize_torch_transform
    from nafrec.seg_inference import load_rfdetr_model, masks_to_polygons, predict_masks
    sys.path.insert(0, str(REPO / "deephoard"))
    from segment_rfdetr import default_ckpt
    import cv2
    dbg = FIX / "debug"
    dbg.mkdir(exist_ok=True)
    model = load_rfdetr_model(default_ckpt(), device="cuda", batch_size=1, fp16=False)
    ref = {json.loads(l)["image"]: json.loads(l)["lines"] for l in (FIX / "boxes_jpg.jsonl").open(encoding="utf-8")}
    for p in sorted((FIX / "panels_jpg").glob("*.jpg")):
        lm, lc, rm, rc, shape = predict_masks(model, str(p), max_size=768, confidence_threshold=0.15)
        lp, lconf, lbox, *_ = masks_to_polygons(lm, lc, rm, rc, shape)
        lines = [{"bbox": [int(round(float(v))) for v in bb], "conf": round(float(c), 3)} for bb, c in zip(lbox, lconf)]
        lines.sort(key=lambda l: (l["bbox"][1] + l["bbox"][3], l["bbox"][0]))
        pre = preprocess_resize_torch_transform(load_with_torchvision(str(p)), max_size=768, normalize=False)
        pre = pre[0].numpy()  # the three channels are equal (grayscale JPEG read as RGB)
        cv2.imencode(".png", pre)[1].tofile(str(dbg / f"{p.stem}_pre.png"))
        np.packbits(lm.astype(np.uint8).reshape(len(lm), -1), axis=1).tofile(str(dbg / f"{p.stem}.masks.bin"))
        meta = {"image_shape": list(shape), "mask_hw": list(lm.shape[1:]) if len(lm) else list(pre.shape),
                "n_masks": int(len(lm)), "line_confs": [float(c) for c in lc], "lines": lines,
                "same_as_segment_rfdetr": lines == ref.get(p.name)}
        (dbg / f"{p.stem}.json").write_text(json.dumps(meta), encoding="utf-8")
        print(p.name, len(lm), "masks", len(lines), "lines", "same" if meta["same_as_segment_rfdetr"] else "DIFFERENT", flush=True)
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "panels":
        panels(sys.argv[2:])
    elif mode == "boxes":
        boxes()
    elif mode == "debug":
        debug()
    else:
        sys.exit(__doc__)
