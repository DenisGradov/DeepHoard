"""Per-line CTC posteriors of a Kraken recognition model, for the search of the languages other than Russian.

Runs in the main environment, as a process of its own: the model file is read and run by latin_net.py with plain torch,
so Kraken itself is not needed (it has no build for Windows). The search starts it before the keyword pass
(deephoard/search.py, --lang pl) and reads what it leaves on disk.

For every panel image of a boxes jsonl the same line crops are taken as deephoard.search.prepare takes for the CRNN
(bbox +- 8 px; lines narrower than 60 px or lower than 4 px are skipped), read by the Kraken model, and the
per-frame log posteriors are written to <out>/<panel>.npz (bboxes, w = crop widths, l0..lN = T x C float16).
The search puts frame t at x = x0 - 8 + t * w / T. The frames of the white padding are kept: the network gives the
first letter of a line in its very first frame, so cutting them loses that letter (the place is off by at most the
padding, less than a letter). In an NFD model (letters with diacritics are a base letter plus a combining
mark, as in McCATMuS) the combining marks are folded into the blank: "Wiśniewski" is read as "Wisniewski", and the
keyword pass folds ń onto n anyway (deephoard/langs.py).
<out>/../codec.json: class id -> character ("" for the blank and the folded marks), shared by all books of a model.

    python deephoard/kraken_post.py --model <x.mlmodel> --pages <panels dir> --boxes <boxes.jsonl> --out <dir>
Resumable: a panel whose .npz exists is skipped.
"""
from __future__ import annotations

import argparse
import json
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image


def npz_name(image: str) -> str:
    """File name of a panel's posteriors: the panel path with its folders joined by '__' (panels of one book may sit
    in subfolders with the same file names)."""
    return re.sub(r"[\\/]", "__", str(Path(image).with_suffix(""))) + ".npz"


def codec_of(net) -> tuple[list[str], list[int]]:
    c2l = net.codec
    n = max(l for v in c2l.values() for l in v) + 1
    codec = [""] * n
    for ch, labs in c2l.items():
        if len(labs) == 1:
            codec[labs[0]] = ch
    comb = [i for i, ch in enumerate(codec) if ch and unicodedata.combining(ch)]
    return codec, comb


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--pages", required=True, type=Path)
    ap.add_argument("--boxes", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cpu", help="cpu, cuda or mps")
    ap.add_argument("--pad", type=int, default=16, help="white padding left and right, in pixels after scaling")
    a = ap.parse_args()
    from latin_net import load  # this file runs as a script, so its folder is on the path
    net = load(a.model, a.device)
    codec, comb = codec_of(net)
    a.out.mkdir(parents=True, exist_ok=True)
    cfile = a.out.parent / "codec.json"
    table = [("" if i in comb else c) for i, c in enumerate(codec)]
    if cfile.exists() and json.loads(cfile.read_text(encoding="utf-8")) != table:
        raise SystemExit(f"{cfile} belongs to another model: give another --out for {a.model.name}")
    cfile.write_text(json.dumps(table, ensure_ascii=False), encoding="utf-8")
    print(f"Kraken reader {a.model.name}: {len(codec)} classes"
          + (f", {len(comb)} combining marks folded into the blank" if comb else ""), flush=True)
    n_img = n_lines = 0
    t0 = time.time()
    rows = [json.loads(l) for l in a.boxes.open(encoding="utf-8") if l.strip()]
    for r in rows:
        dst = a.out / npz_name(r["image"])
        if dst.exists():
            continue
        p = a.pages / r["image"]
        if not p.exists():
            continue
        page = Image.open(p).convert("L")
        kept = [[int(v) for v in ln["bbox"]] for ln in r["lines"]]
        kept = [bb for bb in kept if not (bb[2] - bb[0] < 60 or bb[3] - bb[1] < 4)]
        arrays, ws = {}, []
        for j, (x0, y0, x1, y1) in enumerate(kept):
            im = page.crop((max(0, x0 - 8), max(0, y0 - 8), x1 + 8, y1 + 8))
            ws.append(im.width)
            x = net.tensor(im, a.pad)
            prob = net.probs(x).T  # T x C probabilities
            if comb:
                prob[:, 0] += prob[:, comb].sum(1)
                prob[:, comb] = 0.0
            arrays[f"l{j}"] = np.log(np.clip(prob, 1e-8, 1.0)).astype(np.float16)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, bboxes=np.array(kept, dtype=np.int32).reshape(-1, 4), w=np.array(ws, dtype=np.int32), **arrays)
        tmp.replace(dst)
        n_img += 1
        n_lines += len(kept)
        if n_img % 25 == 0:
            print(f"  Kraken reader: {n_img} panels, {n_lines} lines, {time.time() - t0:.0f} s", flush=True)
    print(f"Kraken reader: {n_img} new panels, {n_lines} lines -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
