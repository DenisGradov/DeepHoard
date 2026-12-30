#!/usr/bin/env python3
"""DeepHoard surname search over whole films of scanned parish registers (v4).

    python -m deephoard.search --q Иванов --pages <frames dir> --segmenter rfdetr --name "My film"
    python -m deephoard.search --queries examples/queries.txt --pages <panels dir> --boxes <boxes.jsonl>
    python -m deephoard.search --q Иванов                     # every film of books.json whose pages exist
    python -m deephoard.search --queries q.txt --report-only  # rebuild the HTML/jsonl pages from saved runs
    python -m deephoard.search --lang pl --q Kowalczuk --pages <panels dir> --segmenter rfdetr   # Polish / Latin cursive

Languages (--lang, deephoard/langs.py): ru (default) is the search described below. pl uses a Kraken CTC model as
the small reader (run first, deephoard/kraken_post.py) and a Polish TrOCR as the large
recogniser; the record binding (v4) is Russian-only. Models: tools/get_lang_models.py.

How a page (= film frame, both half-pages) is scored for a surname (v3 part):
  1. every line of the frame (line boxes from --boxes / books.json, or found by RF-DETR) is read by the small CTC
     reader achimrabus/crnn-ctc-russian (zero-shot, batched on the GPU, exact same output as one line at a time);
  2. a keyword pass over its posteriors scores every case form of the surname (е/ѣ, и/і/ї, ф/ѳ folded, final ъ
     optional) on every line; the best line and the second best line are kept; a surname split over a line end
     ("Симен-|ко": prefix at the end of line i + suffix at the start of the next line) competes for the top-1
                                                                                                   --no-split
  3. the big recogniser e10 scores the surname tokens on the best span (surname-token LLR), with the CTC reader's
     own greedy text left of the span as context (a split candidate is scored on a stitched image);
  4. page score = logistic of [CTC top-1, LLR, CTC of that span, CTC margin top-1 - top-2, surname length]
     (data/weights_v3.json, fitted once on one test film);
  5. optional per-query profile profiles/<query>.json: extra spellings (variants), known false alarms (traps,
     scored at the candidate span; a candidate that a trap fits better is demoted), own threshold   --no-profile
  6. more finds of the same frame (Russian books): every other place whose CTC score is at least MORE_CTC,
     on other lines or further along the same line (a line box often runs over two columns of the page), and that
     does not cover the same written word is scored the same way (the margin is taken to the best line that is not
     a find) and kept in the frame's result as "more"; in <query>.jsonl each is a row of its own with
     "nth" (2, 3, ...) and "mid", the key of its mark. The first find of a frame is scored exactly as before.
     A surname split over a line end can be one more find too. On a frame with MORE_MANY or more such lines and no find
     at the 2 % threshold the other finds are left out: chance likenesses on a badly read page look like that. One kind
     stays: a place on the line of the first find, at the 5 % threshold as the first find is, that the small reader
     reads within MORE_TWIN of it (a short surname in both columns of one line box).
                                                                                                    --no-more
v4 part, only for films with a FamilySearch index on disk (fs_index.by_frame(<9-digit film number>)):
  * every frame's index records are bound to bands of lines (bind_core.py; reading order per film 'spread' or
    'page after page', decided on the first 20 indexed frames)                                       --no-bind
  * for a surname that a record of the frame carries, alternative written forms (other gender, more cases,
    feminine -> masculine) are scored only inside that record's band, single line and split over two lines;
    page score = max(v3 score, g(alt) - margin)                                                       --alt-margin
  * <query>.listB.jsonl = hits whose span lies in the band of a record carrying the surname with that record's
    given name / patronymic found there; role label on spreads (left page = indexed role side, right page =
    godparent/surety side).
  The alternative-form boost only applies to pages whose index lists the surname: it finds the written form on
  them, not new pages beyond the index.

Outputs in the output folder (DEEPHOARD_OUT or --out; with --tag in <out>/<tag>/): <query>.html (line crops, best
first), <query>.jsonl (ranked pages), <query>.listB.jsonl, summary.json / summary.txt, index.html, runs/<film>.jsonl
(per-frame results, used to resume). With --live also live.json, <query>.live.jsonl and <query>_live_crops/ while the
film is being read: the finds so far, removed once the reports are written. Results are CANDIDATES to be checked on
the image, not facts.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from . import bind_post as BP
from . import config, langs
from . import power as SP
from . import v3core as V
from .crnn_model import CRNN
from .ctc import viterbi_lines
from .device import DEVICE, empty_cache, synchronize, trim_cache
from .textnorm import frame_of, nrm

PKG = Path(__file__).resolve().parent
OUT = config.OUT
BOOKS = config.BOOKS
WEIGHTS = config.WEIGHTS
RUNS = OUT / "runs"
DEMOTE = 10.0
CRNN_CKPT = config.CRNN_CKPT
NEG = -1e4
FL = -60.0
MORE_CTC = -12.0  # the small reader's score a place needs to be looked at as one more find of the frame
MORE_MANY = 4     # this many such lines on one frame and not one find at the 2 % threshold: chance likenesses on a badly
                  # read page, the other finds are left out. With such a find the word is on the page (a village every
                  # record repeats), and all its places are shown
MORE_TWIN = 1.0   # ... except a place further along the line of the first find that the small reader reads this close to
                  # it: one line box over two columns, the surname in both. A short surname has no find at the 2 % threshold
XPU_COLS = 256  # Intel Arc: the width of a CTC-reader chunk is rounded up to this, and a chunk is filled up to crnn_batch
#                 lines. The added columns and lines are masked: the output stays the same, to the last bit
NOTE = ("These are candidates to check on the image, not established facts. The model gets surnames wrong: on three "
        "test films at the \"5 % false alarms\" threshold it finds about three quarters of the surnames of the FamilySearch index, "
        "and each find below the threshold is more often false than true. Read the crop, not the machine text under it.")
NOTE_OTHER = ("These are candidates to check on the image, not established facts. The model gets surnames wrong; how often "
              "at each threshold is measured in docs/languages.md. Read the crop, not the machine text under it.")
THR_SRC = "fitted on three test films"


def sync():
    synchronize()
    return time.time()


def safe_name(q: str) -> str:
    return re.sub(r"[^\w-]", "_", q)


# ---------------------------------------------------------------- books and frames

def book_key(pages: str, lines: str | None) -> str:
    name = Path(pages).name
    if re.fullmatch(r"\d{9}", name):
        return name
    return safe_name(Path(lines).stem if lines else name)


def load_books(sel: str) -> list[dict]:
    """books.json: [{"name", "pages": panels folder, "lines": boxes jsonl}], paths relative to the file's folder."""
    if not BOOKS.exists():
        sys.exit(f"no books file {BOOKS}: give --pages (and --boxes or --segmenter rfdetr), or set DEEPHOARD_BOOKS")
    base = BOOKS.resolve().parent
    books = json.loads(BOOKS.read_text(encoding="utf-8"))
    out = []
    for b in books:
        b = dict(b)
        b["key"] = book_key(b["pages"], b["lines"])
        b["pages_dir"] = base / b["pages"]
        b["boxes"] = base / b["lines"]
        if not b["pages_dir"].exists() or not b["boxes"].exists():
            print(f"skip {b['key']}: pages or boxes missing", flush=True)
            continue
        if sel != "all" and b["key"] not in sel.split(","):
            continue
        out.append(b)
    return out


def frames_from_boxes(boxes: Path) -> dict[str, list[tuple[str, list]]]:
    """frame -> [(panel image, [bbox, ...])]; any stored text is ignored."""
    by = defaultdict(list)
    for l in boxes.open(encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        by[frame_of(r["image"])].append((r["image"], [[int(v) for v in ln["bbox"]] for ln in r["lines"]]))
    return dict(sorted(by.items()))


def prepare_post(post_dir: Path, pages_dir: Path, panels: list[tuple[str, list]]):
    """CPU, Kraken reader: load the panels and the per-line posteriors that kraken_post.py left in post_dir (same
    lines, same order as prepare). arrs are T x C log posteriors; sx puts frame t at x = x0 - 8 + t * 8 * sx."""
    from .kraken_post import npz_name
    pages, arrs, meta = {}, [], []
    for image, bboxes in panels:
        p = pages_dir / image
        f = post_dir / npz_name(image)
        if not p.exists() or not f.exists():
            continue
        pages[image] = Image.open(p).convert("L")
        d = np.load(f)
        kept = [bb for bb in bboxes if not (bb[2] - bb[0] < 60 or bb[3] - bb[1] < 4)]
        if [list(map(int, b)) for b in d["bboxes"]] != kept:
            sys.exit(f"the Kraken posteriors of {image} were made for other line boxes: delete {f} and run again")
        for j, bb in enumerate(kept):
            lp = d[f"l{j}"].astype(np.float32)
            arrs.append(lp)
            meta.append({"image": image, "bbox": bb, "sx": float(d["w"][j]) / (8.0 * lp.shape[0])})
    return pages, arrs, meta


def check_kraken(lang: "langs.Lang"):
    """Exit with a clear message when the language's reader is missing."""
    model = lang.kraken_model
    if not model or not model.exists():
        sys.exit(f"reader for --lang {lang.code} not found: {model} (python tools/get_lang_models.py {lang.code})")


def kraken_posteriors(lang: "langs.Lang", key: str, pages_dir: Path, boxes: Path, out_root: Path) -> Path:
    """Run the language's Kraken reader over a book (resumable) -> its posteriors folder."""
    model = lang.kraken_model
    post = out_root / "kraken_post" / safe_name(model.stem) / key
    dev = "cuda" if DEVICE == "cuda" else "cpu"  # this small LSTM model is slower on MPS than on the CPU
    cmd = [sys.executable, "-X", "utf8", str(PKG / "kraken_post.py"), "--model", str(model), "--pages", str(pages_dir),
           "--boxes", str(boxes), "--out", str(post), "--device", dev]
    subprocess.run(cmd, check=True)
    return post


def prepare(pages_dir: Path, panels: list[tuple[str, list]]):
    """CPU: load the panels, crop and resize every line to 128 px high for the CRNN."""
    pages, arrs, meta = {}, [], []
    for image, bboxes in panels:
        p = pages_dir / image
        if not p.exists():
            continue
        page = Image.open(p).convert("L")
        pages[image] = page
        for bb in bboxes:
            x0, y0, x1, y1 = bb
            if x1 - x0 < 60 or y1 - y0 < 4:
                continue
            im = page.crop((max(0, x0 - 8), max(0, y0 - 8), x1 + 8, y1 + 8))
            w_crop = im.width
            im = im.resize((max(16, int(128 * im.width / im.height)), 128), Image.LANCZOS)
            arrs.append((np.asarray(im, dtype=np.float32) / 255.0 - 0.5) / 0.5)
            meta.append({"image": image, "bbox": bb, "sx": w_crop / im.width})
    return pages, arrs, meta


# ---------------------------------------------------------------- the pipeline

def out_of_memory(e: Exception) -> bool:
    """torch.OutOfMemoryError on CUDA, a RuntimeError "... out of memory" on MPS; Intel's driver has words of its own
    (UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY)."""
    t = str(e).lower()
    return "out of memory" in t or "out_of_device_memory" in t


class FastSearch:
    def __init__(self, max_frac: float = 0.45, crnn_batch: int = 32, kw_chunk: int = 1536,
                 new_forms: bool = False, split: bool = True, profiles: dict | None = None,
                 bind: bool = True, alt_margin: float = 2.0, order: str = "auto", alt_gen: str = "old",
                 lang: "langs.Lang | None" = None, post_root: Path | None = None, more: bool = True):
        self.lang = lang or langs.ACTIVE
        self.kraken = self.lang.reader == "kraken"
        self.more = more and not self.kraken  # measured on Russian books only
        self._more: dict[str, list] = {}
        if not self.kraken and not CRNN_CKPT.exists():
            sys.exit(f"CTC reader not found: {CRNN_CKPT} (set DEEPHOARD_CRNN or put best_model.pt there)")
        bind = bind and self.lang.bind
        self.bind, self.alt_margin, self.order, self.alt_gen = bind, alt_margin, order, alt_gen
        self.post_dir = None  # the current book's Kraken posteriors (set by main before run_book)
        self.prm = BP.load_params() if bind else None
        self._lps = None
        from .engine import Engine  # e10 (number format: device.model_dtype); sets the per-process GPU memory fraction
        self.eng = Engine(model_path=self.lang.verifier, max_frac=max_frac, dec_batch=192, need_mib=3000)
        self.new_forms, self.split = new_forms, split
        self.profiles = profiles or {}  # sn -> profile dict
        if self.kraken:
            codec = json.loads((post_root / "codec.json").read_text(encoding="utf-8"))
            self.i2c = dict(enumerate(codec))
            self.c2i = {c: i for i, c in self.i2c.items() if c}
            self.C = len(codec)
            self.crnn = None
        else:
            ck = torch.load(CRNN_CKPT, map_location="cpu", weights_only=False)
            self.i2c = {int(k): v for k, v in ck["idx2char"].items()}
            self.c2i = {v: k for k, v in self.i2c.items()}
            self.C = len(self.i2c) if max(self.i2c) + 1 == len(self.i2c) else max(self.i2c) + 1
            self.crnn = CRNN(num_classes=ck["model_state_dict"]["fc.weight"].shape[0])
            self.crnn.load_state_dict(ck["model_state_dict"])
            self.crnn = self.crnn.to(DEVICE).eval()
        self.scan_index = None
        self.crnn_batch = crnn_batch
        self.crnn_cols = 0  # cap on lines x width of a CRNN chunk, set the first time the card runs out of memory
        self.kw_chunk = kw_chunk
        w = json.loads(WEIGHTS.read_text(encoding="utf-8"))
        self.coef = np.array(w["coef"], float)
        self.intercept = float(w["intercept"])
        self.thr5 = float(w["threshold_5pct"])
        self.thr2 = float(w["threshold_2pct"])
        self.split_llr = w.get("split_llr", "stitch")
        self.split_flag = len(self.coef) == 6
        self.trap_w = w.get("trap_feature")  # {"d_ctc": w1, "d_llr": w2} for trap_mode "feature"
        self.hy = sorted(self.c2i[c] for c in V.HY if c in self.c2i)
        self._kw: dict[str, list] = {}
        self._forms: dict[str, list] = {}
        self._traps: dict[str, list] = {}
        self.T = defaultdict(float)
        self.N = defaultdict(int)
        if self.crnn is not None:
            with torch.no_grad():
                self.crnn(torch.zeros(1, 1, 128, 512, device=DEVICE))

    def prepare(self, pages_dir: Path, panels):
        """CPU part of a frame: line crops for the CRNN, or the Kraken posteriors of the current book."""
        if self.kraken:
            return prepare_post(self.post_dir, pages_dir, panels)
        return prepare(pages_dir, panels)

    def forms(self, sn):
        if sn not in self._forms:
            pr = self.profiles.get(sn, {})
            self._forms[sn] = V.forms_for(sn, pr.get("variants", []), self.new_forms)
            self._traps[sn] = V.trap_forms(pr.get("traps", []), self._forms[sn])
        return self._forms[sn]

    def kws(self, sns):
        out = []
        for sn in sns:
            if sn not in self._kw:
                fs_ = self.forms(sn)
                if self.lang.code != "ru":
                    # The keyword pass has a free end: a form scores at least as well as any form that extends it
                    # (Kowalczuk >= Kowalczukowa: the extension's path cut after "k" leaves its last frames free), and a
                    # tie keeps the earlier, shorter form. So the extensions never win: leave them out of the pass.
                    # Same results, far fewer keywords for Polish case endings.
                    fs_ = [f for f in fs_ if not any(g != f and f.startswith(g) for g in fs_)]
                self._kw[sn] = [(sn, f, e) for f in fs_ for e in [V.ext_of(f, self.c2i)] if e]
            out += self._kw[sn]
        return out

    @torch.no_grad()
    def crnn_pass(self, arrs):
        """-> Z (L x T x C on GPU, frames normalised by their best class, NEG padding), lengths."""
        L = len(arrs)
        if self.kraken:  # posteriors read beforehand by the Kraken reader
            lens = [a.shape[0] for a in arrs]
            Z = torch.full((L, max(lens), arrs[0].shape[1]), NEG)
            for i, a in enumerate(arrs):
                t = torch.from_numpy(a)
                Z[i, :lens[i]] = t - t.max(-1).values[:, None]
            return Z.to(DEVICE), lens
        order = sorted(range(L), key=lambda i: arrs[i].shape[1])
        res = [None] * L
        # A chunk holds at most crnn_batch lines. Long lines (printed books, wide spreads) can still run the card out
        # of memory: the chunk is then halved, and from then on chunks are also capped by lines x width (crnn_cols).
        chunks, cur = [], []
        for i in order:
            full = len(cur) >= self.crnn_batch or (self.crnn_cols and (len(cur) + 1) * arrs[i].shape[1] > self.crnn_cols)
            if cur and full:
                chunks.append(cur); cur = []
            cur.append(i)
        if cur:
            chunks.append(cur)
        while chunks:
            ch = chunks.pop(0)
            W = max(arrs[i].shape[1] for i in ch)
            rows = len(ch)
            if DEVICE == "xpu":  # few different shapes: Intel's driver builds its programs anew for each one (XPU_COLS)
                W = -(-W // XPU_COLS) * XPU_COLS
                rows = rows if self.crnn_cols else max(rows, self.crnn_batch)
            oom = False
            try:
                if rows == 1 and DEVICE != "xpu":
                    outs = self.crnn(torch.from_numpy(arrs[ch[0]][None, None].copy()).to(DEVICE))[:, 0][None]
                else:
                    x = np.zeros((rows, 1, 128, W), np.float32)
                    for j, i in enumerate(ch):
                        x[j, 0, :, :arrs[i].shape[1]] = arrs[i]
                    outs = V.crnn_exact(self.crnn, torch.from_numpy(x).to(DEVICE),
                                        [arrs[i].shape[1] for i in ch] + [16] * (rows - len(ch)))  # masked: = batch 1
            except RuntimeError as e:
                if rows == 1 or not out_of_memory(e):
                    raise
                oom = True
            if oom:  # out of the except block, so the failed tensors are already freed
                empty_cache()
                # min: a wider chunk built before the cap was set must not raise it back to a size known to fail
                self.crnn_cols = min(self.crnn_cols or rows * W, rows * W // 2)
                if len(ch) == 1:  # Arc only: one line in a filled-up chunk; with crnn_cols set it is not filled up again
                    chunks.insert(0, ch)
                    continue
                h = len(ch) // 2
                chunks[:0] = [ch[:h], ch[h:]]
                continue
            for j, i in enumerate(ch):
                l = outs[j]
                res[i] = l - l.max(-1).values[:, None]
            trim_cache()
        lens = [r.shape[0] for r in res]
        Z = torch.full((L, max(lens), res[0].shape[1]), NEG, device=DEVICE)
        for i, r in enumerate(res):
            Z[i, :lens[i]] = r
        return Z, lens

    def greedy(self, ids, t0=None, t1=None):
        out, prev = [], -1
        for t, i in enumerate(ids):
            if t1 is not None and t > t1:
                break
            if i and i != prev and (t0 is None or t >= t0):
                out.append(self.i2c.get(i, ""))
            prev = i
        return "".join(out)

    @torch.no_grad()
    def keyword_pass(self, Z, sns):
        """sn -> (best line score, its line, t0, t1, form, second-best line score)."""
        kws = self.kws(sns)
        L = Z.shape[0]
        best = {}
        for c0 in range(0, len(kws), self.kw_chunk):
            ch = kws[c0:c0 + self.kw_chunk]
            end, ta, tb = viterbi_lines(Z, [e for _, _, e in ch], self.C, Z.device)
            end, ta, tb = end.cpu(), ta.cpu(), tb.cpu()
            for j, (sn, f, _) in enumerate(ch):
                col = end[:, j]
                if sn not in best:
                    best[sn] = [col.clone(), ta[:, j].clone(), tb[:, j].clone(), [f] * L]
                else:
                    b = best[sn]
                    upd = col > b[0]
                    b[0] = torch.where(upd, col, b[0])
                    b[1] = torch.where(upd, ta[:, j], b[1])
                    b[2] = torch.where(upd, tb[:, j], b[2])
                    for i in torch.nonzero(upd).flatten().tolist():
                        b[3][i] = f
        out = {}
        self._more = {}
        for sn, (sc, ta, tb, fs) in best.items():
            k = L if self.more else min(2, L)
            v, li = (x[:k] for x in sc.sort(descending=True, stable=True))    # of equal lines the upper one is first
            i = int(li[0])
            out[sn] = (float(v[0]), i, int(ta[i]), int(tb[i]), fs[i], float(v[1]) if k > 1 else FL)
            if self.more and float(v[0]) >= MORE_CTC:  # the best place of every line, best first
                self._more[sn] = [(float(v[n]), int(li[n]), int(ta[int(li[n])]), int(tb[int(li[n])]), fs[int(li[n])])
                                  for n in range(k)]
        for sn, again in self.repeats(Z, self._more).items():
            self._more[sn] = sorted(self._more[sn] + again, key=lambda c: -c[0])
        return out

    def repeats(self, Z, firsts):
        """The further places of a surname on a line that has it already. firsts: sn -> [(score, line, t0, t1, form)], the
        best place of each line -> sn -> the same tuples for the other places at MORE_CTC or better.
        The frames of a place already found are closed and the line is asked again, until nothing is left on it. All
        (line, surname) pairs of the frame go through one pass together."""
        out = defaultdict(list)
        ask = [(sn, c[1], [(c[2], c[3])]) for sn, cs in firsts.items() for c in cs if c[0] >= MORE_CTC]
        while ask:
            kws = self.kws(sorted({sn for sn, _, _ in ask}))
            Zr = Z[[l_ for _, l_, _ in ask]]                       # a copy: the frames are closed only here
            for r, (_, _, shut) in enumerate(ask):
                for a_, b_ in shut:
                    Zr[r, a_:b_ + 1] = NEG
            best = [None] * len(ask)
            for c0 in range(0, len(kws), self.kw_chunk):
                ch = kws[c0:c0 + self.kw_chunk]
                end, ta, tb = (x.cpu() for x in viterbi_lines(Zr, [e for _, _, e in ch], self.C, Z.device))
                cols = defaultdict(list)
                for j, (sn, _, _) in enumerate(ch):
                    cols[sn].append(j)
                for r, (sn, l_, _) in enumerate(ask):
                    if cols[sn]:
                        j = cols[sn][int(end[r, cols[sn]].argmax())]
                        if best[r] is None or float(end[r, j]) > best[r][0]:
                            best[r] = (float(end[r, j]), l_, int(ta[r, j]), int(tb[r, j]), ch[j][1])
            more = []
            for (sn, l_, shut), c in zip(ask, best):
                if c is not None and c[0] >= MORE_CTC:
                    out[sn].append(c)
                    more.append((sn, l_, shut + [(c[2], c[3])]))
            ask = more
        return out

    def more_lines(self, sn, used, meta):
        """The other places of the frame worth showing as finds of sn -> ([(score, line, t0, t1, form)], background,
        how many other lines have such a place).
        used: the places (line, (t0, t1)) of the first find. A place that covers the same written word as a find
        already taken (the segmenter sometimes boxes one line twice) is dropped. background = the best line that is not a find."""
        def span(l_, a_=None, b_=None):
            m = meta[l_]
            if a_ is None:
                return m["image"], m["bbox"][1], m["bbox"][3], m["bbox"][0], m["bbox"][2]
            return (m["image"], m["bbox"][1], m["bbox"][3], m["bbox"][0] - 8 + a_ * 8 * m["sx"],
                    m["bbox"][0] - 8 + (b_ + 1) * 8 * m["sx"])

        def same(p, q):
            if p[0] != q[0]:
                return False
            oy = min(p[2], q[2]) - max(p[1], q[1])
            return oy > 0.5 * min(p[2] - p[1], q[2] - q[1]) and min(p[4], q[4]) > max(p[3], q[3])
        taken = [span(u, *ab) for u, ab in used]
        keep, bg = [], FL
        cs = self._more.get(sn, [])
        for c in cs:
            v_, l_, a_, b_, _f = c
            sp = span(l_, a_, b_)
            if any(same(sp, t) for t in taken):
                continue
            if v_ < MORE_CTC:
                bg = v_
                break
            taken.append(sp)
            keep.append(c)
        return keep, bg, len({c[1] for c in keep} - {u for u, _ in used})

    def _pre(self, row, ta, word):
        pre = self.greedy(row, t1=ta - 1).rstrip() if ta > 0 else ""
        pre = (pre + " ") if pre else ""
        while len(self.eng.tok(pre + word).input_ids) > 90 and " " in pre.strip():
            pre = pre.split(" ", 1)[1]
        return pre

    def run_frame(self, pages, arrs, meta, sns, keep_lp=False):
        """-> {sn: result dict}. Streams: posteriors live only for this frame (kept on the CPU for the v4 post-pass
        when keep_lp)."""
        if not arrs:
            return {}
        t0 = sync()
        Z, lens = self.scan_index.crnn(arrs, self.crnn_pass) if self.scan_index else self.crnn_pass(arrs)
        if DEVICE == "mps":  # the keyword Viterbi is many tiny steps: ~2.5x faster on the CPU than on MPS
            Z = Z.cpu()
            trim_cache()
        t1 = sync()
        spans = self.keyword_pass(Z, sns)
        splits = {}
        if self.split:
            pairs = V.line_pairs([(m["image"], m["bbox"]) for m in meta])
            if pairs:
                lps = [Z[i, :lens[i]] for i in range(len(lens))]
                splits = V.split_best(lps, pairs, {sn: self.forms(sn) for sn in sns}, self.c2i, self.C, Z.device, self.hy)
        top = {}  # sn -> ("single"|"split", q_ctc, line for traps, ta, tb)
        traps = {}
        for sn, (v, li, ta, tb, f, v2) in spans.items():
            sp = splits.get(sn)
            if sp is not None and sp[0] > v:
                top[sn] = ("split", sp[0], sp[1], sp[3], lens[sp[1]] - 1)
            else:
                top[sn] = ("single", v, li, ta, tb)
            tf = self._traps.get(sn)
            if tf:
                _k, qc, l_, a_, b_ = top[sn]
                traps[sn] = V.trap_ctc(Z[l_, :lens[l_]], a_, b_, tf, self.c2i, self.C, Z.device)

        def split_places(sp):
            """The two pieces of a surname split over a line end: the end of one line, the start of the next."""
            return [(sp[1], (sp[3], lens[sp[1]] - 1)), (sp[2], (0, sp[4]))]
        extras, bgs, xtraps, many = {}, {}, {}, {}  # sn -> other finds of the frame, the background score, their trap scores
        for sn in self._more:
            if top[sn][0] == "single":
                used = [(top[sn][2], (top[sn][3], top[sn][4]))]
            else:
                used = split_places(splits[sn])
            keep, bg, n_lines = self.more_lines(sn, used, meta)
            many[sn] = n_lines
            if keep:
                extras[sn], bgs[sn] = keep, bg
                tf = self._traps.get(sn)
                if tf:
                    xtraps[sn] = [V.trap_ctc(Z[l_, :lens[l_]], a_, b_, tf, self.c2i, self.C, Z.device)
                                  for _v, l_, a_, b_, _f in keep]
        xsplit = {}  # sn -> a surname split over a line end that is one more find (the first find is on other lines)
        if self.more:
            for sn, sp in splits.items():
                if top[sn][0] != "single" or sp[0] < MORE_CTC:
                    continue
                taken = [(top[sn][2], top[sn][3], top[sn][4])] + [c[1:4] for c in extras.get(sn, [])]
                if any(l_ == t[0] and a_ <= t[2] and t[1] <= b_ for l_, (a_, b_) in split_places(sp) for t in taken):
                    continue
                xsplit[sn] = sp
                bgs.setdefault(sn, spans[sn][5])
                many[sn] = many.get(sn, 0) + 1
        t2 = sync()
        ids = Z.argmax(-1).cpu().tolist()
        self._lps = [Z[i, :lens[i]].float().cpu() for i in range(len(lens))] if keep_lp else None
        del Z
        need, items, owner, extra = {}, [], [], []

        def lid(li):
            if li not in need:
                need[li] = len(need)
            return need[li]
        for sn, (v, li, ta, tb, f, v2) in spans.items():
            kind = top[sn][0]
            if kind == "single":
                row = ids[li][:lens[li]]
                sf = f[:1].upper() + f[1:]
                pre = self._pre(row, ta, sf)
                items.append((lid(li), pre + sf, len(pre), len(pre) + len(sf)))
                owner.append((sn, "q"))
                ctx = (lid(li), pre)
            else:
                _v, i, j, a_, b_, fs, k = splits[sn]
                row = ids[i][:lens[i]]
                sf = fs[:1].upper() + fs[1:]
                pre = self._pre(row, a_, sf)
                if self.split_llr == "stitch":
                    m_j = meta[j]
                    x_end = m_j["bbox"][0] - 8 + (b_ + 1) * 8 * m_j["sx"]
                    extra.append((i, j, x_end))
                    items.append((("x", len(extra) - 1), pre + sf, len(pre), len(pre) + len(sf)))
                    owner.append((sn, "q"))
                    ctx = (("x", len(extra) - 1), pre)
                else:
                    p1 = sf[:k]
                    items.append((lid(i), pre + p1 + "-", len(pre), len(pre) + len(p1)))
                    owner.append((sn, "q"))
                    items.append((lid(j), fs[k:], 0, len(fs) - k))
                    owner.append((sn, "q"))
                    ctx = (lid(i), pre)
            if sn in traps and traps[sn][1]:
                tw_ = traps[sn][1]
                tw_ = tw_[:1].upper() + tw_[1:] if " " not in tw_ else tw_
                items.append((ctx[0], ctx[1] + tw_, len(ctx[1]), len(ctx[1]) + len(tw_)))
                owner.append((sn, "trap"))
            for n, (_v, l_, a_, _b, f_) in enumerate(extras.get(sn, [])):
                sf = f_[:1].upper() + f_[1:]
                pre = self._pre(ids[l_][:lens[l_]], a_, sf)
                items.append((lid(l_), pre + sf, len(pre), len(pre) + len(sf)))
                owner.append((sn, ("m", n)))
                if sn in xtraps and xtraps[sn][n][1]:
                    tw_ = xtraps[sn][n][1]
                    tw_ = tw_[:1].upper() + tw_[1:] if " " not in tw_ else tw_
                    items.append((lid(l_), pre + tw_, len(pre), len(pre) + len(tw_)))
                    owner.append((sn, ("mt", n)))
            if sn in xsplit:
                _v, i, j, a_, b_, fs, k = xsplit[sn]
                sf = fs[:1].upper() + fs[1:]
                pre = self._pre(ids[i][:lens[i]], a_, sf)
                if self.split_llr == "stitch":
                    m_j = meta[j]
                    extra.append((i, j, m_j["bbox"][0] - 8 + (b_ + 1) * 8 * m_j["sx"]))
                    items.append((("x", len(extra) - 1), pre + sf, len(pre), len(pre) + len(sf)))
                    owner.append((sn, "ms"))
                else:
                    items.append((lid(i), pre + sf[:k] + "-", len(pre), len(pre) + k))
                    owner.append((sn, "ms"))
                    items.append((lid(j), fs[k:], 0, len(fs) - k))
                    owner.append((sn, "ms"))
        keys = sorted(need, key=need.get)
        from .engine import crop as e10_crop
        ims = [e10_crop(pages[meta[li]["image"]], meta[li]["bbox"], self.eng.tw, self.eng.th) for li in keys]
        ims += [V.stitched(pages[meta[i]["image"]], pages[meta[j]["image"]], meta[i]["bbox"], meta[j]["bbox"], xe,
                           self.eng.tw, self.eng.th) for i, j, xe in extra]
        nl = len(keys)
        items = [((it[0] if not isinstance(it[0], tuple) else nl + it[0][1]),) + tuple(it[1:]) for it in items]
        t3 = sync()
        enc = self.eng.encode(ims)
        t4 = sync()
        llr = self.eng.score(enc, items)
        trim_cache()
        t5 = sync()
        del enc
        got = defaultdict(lambda: {"q": 0.0, "trap": None})
        for (sn, var), val in zip(owner, llr):
            if var == "q":
                got[sn]["q"] += val
            else:
                got[sn][var] = (got[sn].get(var) or 0.0) + val

        def with_trap(sn, base, q_ctc, l, tr, tr_llr):
            """-> (score, trap dict or None): the profile's known false word against the find."""
            if tr is None or tr_llr is None:
                return base, None
            d_ctc = tr[0] - q_ctc
            d_llr = max(FL, tr_llr) - l
            mode = self.profiles.get(sn, {}).get("trap_mode", "demote")
            score = base
            if mode == "feature" and self.trap_w:
                score = base + self.trap_w["d_ctc"] * float(np.clip(d_ctc, -30, 30)) + self.trap_w["d_llr"] * float(np.clip(d_llr, -30, 30))
                dem = score < base
            elif d_ctc > 0 and d_llr > 0:
                score, dem = base - DEMOTE, True
            else:
                dem = False
            return score, {"word": tr[1], "ctc": round(tr[0], 3), "llr": round(tr_llr, 3),
                           "d_ctc": round(d_ctc, 3), "d_llr": round(d_llr, 3), "demoted": dem}

        def single_row(li, ta, tb, f):
            row = ids[li][:lens[li]]
            m = meta[li]
            text_pre = self.greedy(row, t1=ta - 1) if ta > 0 else ""
            text_span = self.greedy(row, t0=ta, t1=tb)
            x0 = m["bbox"][0] - 8 + ta * 8 * m["sx"]
            x1 = m["bbox"][0] - 8 + (tb + 1) * 8 * m["sx"]
            return {"form": f, "image": m["image"], "bbox": m["bbox"], "span_x": [round(x0), round(x1)],
                    "text": self.greedy(row), "mark": [len(text_pre), len(text_pre) + len(text_span)]}

        def split_row(sp):
            _v, i, j, a_, b_, fs, k = sp
            mi, mj = meta[i], meta[j]
            ri, rj = ids[i][:lens[i]], ids[j][:lens[j]]
            text_pre = self.greedy(ri, t1=a_ - 1) if a_ > 0 else ""
            ti = self.greedy(ri)
            tj = self.greedy(rj)
            hj = self.greedy(rj, t1=b_)
            x0 = mi["bbox"][0] - 8 + a_ * 8 * mi["sx"]
            x1 = mj["bbox"][0] - 8 + (b_ + 1) * 8 * mj["sx"]       # where the rest of the word ends on the next line
            bb = [min(mi["bbox"][0], mj["bbox"][0]), mi["bbox"][1], max(mi["bbox"][2], mj["bbox"][2]), mj["bbox"][3]]
            return {"form": f"{fs[:k]}-|{fs[k:]}", "image": mi["image"], "bbox": bb, "span_x": [round(x0), mi["bbox"][2]],
                    "text": ti + " | " + tj, "mark": [len(text_pre), len(ti) + 3 + len(hj)],
                    "split": {"bbox_i": mi["bbox"], "bbox_j": mj["bbox"], "k": k, "x_end": round(x1)}}
        res = {}
        for sn, (v, li, ta, tb, f, v2) in spans.items():
            kind = top[sn][0]
            v_llr = got[sn]["q"]
            sp = splits.get(sn)
            sc_split = max(FL, sp[0]) if sp is not None else FL
            c1, c2, l = max(FL, v), max(FL, v2), max(FL, v_llr)
            if kind == "split":
                x = [sc_split, l, sc_split, min(sc_split - c1, 30.0), float(len(sn))]
            else:
                x = [c1, l, c1, min(c1 - max(c2, sc_split), 30.0), float(len(sn))]
            if self.split_flag:
                x.append(1.0 if kind == "split" else 0.0)
            base = float(np.array(x) @ self.coef + self.intercept)
            score, trap = with_trap(sn, base, x[0], l, traps.get(sn), got[sn]["trap"])
            if kind == "single":
                r = single_row(li, ta, tb, f)
                r["_li"] = li
            else:
                r = split_row(sp)
                r["_li"] = sp[1]
            r.update({"score": round(score, 4), "score_base": round(base, 4), "crnn": round(x[0], 3), "crnn2": round(c2, 3),
                      "crnn_single": round(v, 3), "crnn_split": None if sp is None else round(sp[0], 3), "llr": round(v_llr, 3),
                      "top": kind})
            if trap:
                r["trap"] = trap
            if sn in extras or sn in xsplit:
                bg = max(FL, bgs[sn])
                r["crnn_bg"] = round(bg, 3)
                r["more"] = []
                if sn in xsplit:
                    c_, l2 = max(FL, xsplit[sn][0]), max(FL, got[sn].get("ms", FL))
                    x = [c_, l2, c_, min(c_ - bg, 30.0), float(len(sn))]
                    if self.split_flag:
                        x.append(1.0)
                    base = float(np.array(x) @ self.coef + self.intercept)
                    e = split_row(xsplit[sn])
                    e.update({"score": round(base, 4), "score_base": round(base, 4), "crnn": round(c_, 3), "crnn2": round(bg, 3),
                              "crnn_single": None, "crnn_split": round(c_, 3), "llr": round(l2, 3), "top": "split"})
                    r["more"].append(e)
                for n, (v_, l_, a_, b_, f_) in enumerate(extras.get(sn, [])):
                    c_, l2 = max(FL, v_), max(FL, got[sn].get(("m", n), FL))
                    x = [c_, l2, c_, min(c_ - bg, 30.0), float(len(sn))]
                    if self.split_flag:
                        x.append(0.0)
                    base = float(np.array(x) @ self.coef + self.intercept)
                    score, trap = with_trap(sn, base, c_, l2, xtraps[sn][n] if sn in xtraps else None, got[sn].get(("mt", n)))
                    e = single_row(l_, a_, b_, f_)
                    e.update({"score": round(score, 4), "score_base": round(base, 4), "crnn": round(c_, 3), "crnn2": round(bg, 3),
                              "crnn_single": round(v_, 3), "crnn_split": None, "llr": round(l2, 3), "top": "single"})
                    if trap:
                        e["trap"] = trap
                    r["more"].append(e)
                r["more"] = thin_more(r, many.get(sn, 0), self.thr5, self.thr2)
            res[sn] = r
        self.T["crnn"] += t1 - t0
        self.T["keyword"] += t2 - t1
        self.T["crop_e10"] += t3 - t2
        self.T["llr_enc"] += t4 - t3
        self.T["llr_dec"] += t5 - t4
        self.N["lines"] += len(arrs)
        self.N["llr_calls"] += len(items)
        self.N["llr_lines"] += len(ims)
        self.N["frames"] += 1
        self.N["more"] += sum(len(v) for v in extras.values()) + len(xsplit)
        return res


# ---------------------------------------------------------------- run over a film (resumable)

def run_book(fs: FastSearch, key: str, pages_dir: Path, frames: dict, sns: list[str], name: str, live: LiveFinds | None = None) -> dict:
    run_f = RUNS / f"{key}.jsonl"
    run_f.parent.mkdir(parents=True, exist_ok=True)
    done = defaultdict(set)
    if run_f.exists():
        for l in run_f.open(encoding="utf-8"):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue  # half-written last line of an interrupted run
            done[r["frame"]] |= set(r["q"])
    todo = [(fr, [s for s in sns if s not in done[fr]]) for fr in frames]
    todo = [(fr, q) for fr, q in todo if q]
    print(f"[{key}] {name}: {len(frames)} frames, {len(frames) - len(todo)} already done, {len(todo)} to run", flush=True)
    fs.T.clear()
    fs.N.clear()
    t_cpu = 0.0
    t_all = time.time()
    recs_by = {}
    if fs.bind and re.fullmatch(r"\d{9}", key):
        try:
            from .fs_index import by_frame
            recs_by = by_frame(key) or {}
        except Exception as e:  # no index on disk for this film -> v3 behaviour
            print(f"[{key}] no FS index ({type(e).__name__}); running as v3", flush=True)
            recs_by = {}
    mode = None if fs.order == "auto" else fs.order
    buf = []
    n_idx = 0

    def finish(fh, fr, nl, lines, recs, res, S):
        bands = BP.post_frame(lines, recs, res, mode, fs.prm, fs.c2i, fs.C, fs.hy, margin=fs.alt_margin, S=S, gen=fs.alt_gen)
        fh.write(json.dumps({"frame": fr, "n_lines": nl, "q": res, "v4": {"mode": mode, "n_records": len(recs),
                                                                          "placed": sum(b["placed"] for b in bands)}},
                            ensure_ascii=False) + "\n")

    def decide(fh):
        nonlocal mode
        share, n = BP.r_share([b[2] for b in buf], [b[3] for b in buf], [b[5] for b in buf], fs.prm)
        mode = "seq" if share > 0.3 else "spread"
        print(f"[{key}] reading order from {len(buf)} indexed frames: right-page share {share:.2f} of {n} records -> {mode}", flush=True)
        (RUNS / f"{key}.order.json").write_text(json.dumps({"mode": mode, "r_share": share, "n_records": n, "frames": len(buf)}), encoding="utf-8")
        for b in buf:
            finish(fh, *b)
        buf.clear()
    if recs_by and mode is None and (RUNS / f"{key}.order.json").exists():
        mode = json.loads((RUNS / f"{key}.order.json").read_text(encoding="utf-8"))["mode"]
    if recs_by:
        print(f"[{key}] FS index: {len(recs_by)} indexed frames; binding on", flush=True)
        live = None                 # the scores of such a film are final only after the binding
    if live and todo:
        live.start()
    if todo:
        with ThreadPoolExecutor(max_workers=4) as ex, run_f.open("a", encoding="utf-8") as fh:
            futs = {}
            look = 8
            for j in range(min(look, len(todo))):
                futs[j] = ex.submit(fs.prepare, pages_dir, frames[todo[j][0]])
            for j, (fr, q) in enumerate(todo):
                tw = time.time()
                pages, arrs, meta = futs.pop(j).result()
                t_cpu += time.time() - tw  # time the GPU waited for CPU crops
                if j + look < len(todo):
                    futs[j + look] = ex.submit(fs.prepare, pages_dir, frames[todo[j + look][0]])
                recs = recs_by.get(fr, []) if recs_by else []
                res = fs.run_frame(pages, arrs, meta, q, keep_lp=bool(recs_by))
                if recs_by:
                    lines = [{"lp": lp, "image": m["image"], "bbox": m["bbox"]} for lp, m in zip(fs._lps or [], meta)]
                    S = BP.anchor_scores(lines, recs, fs.c2i, fs.C) if recs and lines else {}
                    if mode is None:
                        buf.append((fr, len(arrs), lines, recs, res, S))
                        n_idx += bool(recs)
                        if n_idx >= 20:
                            decide(fh)
                    else:
                        finish(fh, fr, len(arrs), lines, recs, res, S)
                else:
                    for r_ in res.values():
                        r_.pop("_li", None)
                    fh.write(json.dumps({"frame": fr, "n_lines": len(arrs), "q": res}, ensure_ascii=False) + "\n")
                    if live:
                        live.add(fr, res)
                if SP.level() != "max":
                    fh.flush()
                    SP.gate(time.time() - tw)
                if j % 50 == 0:
                    fh.flush()
                    el = time.time() - t_all
                    print(f"  [{key}] {j + 1}/{len(todo)} {el:.0f}s, {fs.N['lines'] / max(el, 1e-9):.0f} lines/s", flush=True)
            if buf:
                decide(fh)
    wall = time.time() - t_all
    tm = {"book": key, "name": name, "frames_run": len(todo), "frames_total": len(frames), "queries": len(sns),
          "lines": fs.N["lines"], "wall_s": round(wall, 1), "wait_cpu_crops_s": round(t_cpu, 1),
          "crnn_s": round(fs.T["crnn"], 1), "keyword_s": round(fs.T["keyword"], 1),
          "llr_s": round(fs.T["llr_enc"] + fs.T["llr_dec"] + fs.T["crop_e10"], 1),
          "llr_enc_s": round(fs.T["llr_enc"], 1), "llr_dec_s": round(fs.T["llr_dec"], 1),
          "llr_calls": fs.N["llr_calls"], "llr_lines": fs.N["llr_lines"], "more_finds": fs.N["more"],
          "lines_per_s": round(fs.N["lines"] / max(wall, 1e-9), 1),
          "s_per_frame": round(wall / max(1, len(todo)), 3)}
    if fs.scan_index:
        tm["scan_index"] = dict(fs.scan_index.stats)
    if todo:
        print(f"[{key}] timing: CTC pass {tm['crnn_s']} s, keyword pass {tm['keyword_s']} s, LLR {tm['llr_s']} s "
              f"({tm['llr_calls']} calls on {tm['llr_lines']} lines), waiting for CPU crops {tm['wait_cpu_crops_s']} s, "
              f"total {tm['wall_s']} s = {tm['s_per_frame']} s/frame, {tm['lines_per_s']} lines/s", flush=True)
        with (RUNS / "timing.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({**tm, "at": time.strftime("%Y-%m-%d %H:%M")}, ensure_ascii=False) + "\n")
    return tm


def load_run(key: str) -> dict[str, dict]:
    """frame -> {sn: result} (later lines win)."""
    out = defaultdict(dict)
    f = RUNS / f"{key}.jsonl"
    if f.exists():
        for l in f.open(encoding="utf-8"):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            out[r["frame"]].update(r["q"])
    return out


# ---------------------------------------------------------------- reports

def thin_more(r: dict, n_lines: int, thr5: float, thr2: float) -> list[dict]:
    """The other finds of a frame that are kept. r: the first find with its "more"; n_lines: how many other lines have a
    place at MORE_CTC or better. MORE_MANY such lines and no find at the 2 % threshold look like chance likenesses on a
    badly read page: only a twin of the first find is kept then, a place on the same line box that is a find at the 5 %
    threshold itself, as the first find is, and that the small reader reads within MORE_TWIN of it."""
    more = r["more"]
    if n_lines < MORE_MANY or max(e["score"] for e in [r, *more]) >= thr2:
        return more
    if r["score"] < thr5:
        return []
    return [e for e in more if e["image"] == r["image"] and e["bbox"] == r["bbox"] and e["score"] >= thr5
            and e["crnn"] >= r["crnn"] - MORE_TWIN]


def frame_rows(b: dict, fr: str, d: dict) -> list[dict]:
    """The report rows of one surname on one frame: its first find, then the other finds of the frame as rows of their own."""
    out = [{"book": b["key"], "book_name": b["name"], "frame": fr, **{k: v for k, v in d.items() if k != "more"}}]
    boxes = {(d["image"], *d["bbox"][:2])}
    for n, e in enumerate(d.get("more") or [], 2):
        mid = f"{e['image']}#{e['bbox'][0]},{e['bbox'][1]}"
        place = (e["image"], *e["bbox"][:2])
        if place in boxes:                  # one more find on the same line: its mark needs the place on the line too
            mid += f",{e['span_x'][0]}"
        boxes.add(place)
        out.append({"book": b["key"], "book_name": b["name"], "frame": fr, **e, "nth": n, "mid": mid})
    for r in out:
        r["score_v3"] = r["score"]
        r["score"] = r.get("score_v4", r["score"])
    return out


def find_boxes(r: dict) -> list[tuple]:
    """Where the surname is written, in pixels of the page image: one box, or two for a word carried over to the next
    line (its beginning at the end of one line, the rest at the start of the next)."""
    x0, y0, x1, y1 = r["bbox"]
    sx0, sx1 = sorted(r["span_x"])
    sp = r.get("split")
    if not sp:
        return [(sx0, y0 - 4, sx1, y1 + 4)]
    (_, iy0, _, iy1), (jx0, jy0, jx1, jy1) = sp["bbox_i"], sp["bbox_j"]
    end = sp.get("x_end")
    if end is None:                     # a result of an older version: about where the marked letters of that line end
        head, _, rest = r["text"].partition(" | ")
        end = jx0 + (jx1 - jx0) * (r["mark"][1] - len(head) - 3) / max(1, len(rest))
    return [(sx0, iy0 - 4, sx1, iy1 + 4), (jx0, jy0 - 4, min(jx1, max(jx0 + 20, round(end))), jy1 + 4)]


def save_crop(page: Path, r: dict, to: Path) -> None:
    """The line of a find with a little of the page around it, the place of the surname in a red box."""
    im = Image.open(page).convert("RGB")
    x0, y0, x1, y1 = r["bbox"]
    h = y1 - y0
    box = (max(0, x0 - 60), max(0, y0 - int(0.8 * h)), min(im.width, x1 + 60), min(im.height, y1 + int(0.8 * h)))
    c = im.crop(box)
    d = ImageDraw.Draw(c)
    for bx0, by0, bx1, by1 in find_boxes(r):
        d.rectangle((bx0 - box[0], by0 - box[1], bx1 - box[0], by1 - box[1]), outline=(220, 40, 40), width=2)
    c.save(to, quality=85)


class LiveFinds:
    """The finds of a film while it is still being read (--live), for the program's page: only lines above the 5 %
    threshold, with the scores the final report will give them. Files of their own, so a report of an earlier run stays
    whole: live.json (as summary.json), <query>.live.jsonl, <query>_live_crops/. They stay after a stop and are removed
    when the final reports are written. Trouble here (a full disk, a file held by another program) never stops the search."""
    EVERY = 15.0        # seconds between two writes, at least; written only when there is something new

    def __init__(self, book: dict, sns: dict[str, str], thr: dict[str, float], thr5: float, thr2: float, top: int):
        self.b, self.sns, self.thr, self.thr5, self.thr2, self.top = book, sns, thr, thr5, thr2, top
        self.rows: dict[str, list[dict]] = {}
        self.frames: dict[str, int] = {}
        self.new: set[str] = set()
        self.at = 0.0
        self.told = False

    def start(self) -> None:
        """The surnames without a final report yet; what an interrupted run found of them comes first."""
        try:
            told = {r["query"] for r in json.loads((OUT / "summary.json").read_text(encoding="utf-8"))["queries"]}
        except (OSError, ValueError, KeyError, TypeError):
            told = set()
        self.rows = {q: [] for q in self.sns if q not in told}
        self.frames = dict.fromkeys(self.rows, 0)
        for fr, res in load_run(self.b["key"]).items():
            self.take(fr, res)
        self.write()

    def take(self, fr: str, res: dict) -> None:
        for q in self.rows:
            d = res.get(self.sns[q])
            if d:
                self.frames[q] += 1
                good = [r for r in frame_rows(self.b, fr, d) if r["score"] >= self.thr[q]]
                if good:
                    self.rows[q] += good
                    self.new.add(q)

    def add(self, fr: str, res: dict) -> None:
        self.take(fr, res)
        if self.new and time.time() - self.at >= self.EVERY:
            self.write()

    def write(self) -> None:
        if not self.new:
            return
        self.at = time.time()
        try:
            for q in sorted(self.new):
                self.write_rows(q)
            js = {"threshold_5pct": self.thr5, "queries": [
                {"query": q, "per_book": {self.b["key"]: {"frames": self.frames[q], "above_5pct": len(rows),
                                                          "above_2pct": sum(r["score"] >= self.thr2 for r in rows)}}}
                for q, rows in self.rows.items()]}
            self.put(OUT / "live.json", json.dumps(js, ensure_ascii=False))
            self.new.clear()
        except Exception as e:  # noqa: BLE001  (only a view of the run: tried again with the next find)
            if not self.told:
                print(f"finds so far not written: {type(e).__name__}: {e}", flush=True)
            self.told = True

    def write_rows(self, q: str) -> None:
        rows, safe = self.rows[q], safe_name(q)
        rows.sort(key=lambda r: -r["score"])
        cdir = OUT / f"{safe}_live_crops"
        cdir.mkdir(parents=True, exist_ok=True)
        for r in rows[:self.top]:
            if "crop" not in r:             # named by its place, not by its rank: the rank changes with every new find
                p = cdir / (hashlib.sha1(f"{r['image']}|{r['bbox']}|{r['span_x']}".encode()).hexdigest()[:16] + ".jpg")
                if not p.exists():
                    save_crop(self.b["pages_dir"] / r["image"], r, p)
                r["crop"] = p.name
        self.put(OUT / f"{safe}.live.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))

    @staticmethod
    def put(p: Path, text: str) -> None:
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, p)

    @staticmethod
    def clear() -> None:
        """The final reports are there: the finds so far go."""
        for p in [OUT / "live.json", *OUT.glob("*.live.jsonl")]:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass                        # held by another program; the final report wins over it anyway
        for p in OUT.glob("*_live_crops"):
            shutil.rmtree(p, ignore_errors=True)


def write_query(q: str, sn: str, books: list[dict], runs: dict, thr5: float, thr2: float, top: int, keep: int,
                profile: dict | None = None, forms: list | None = None, suggest_n: int = 100) -> dict:
    if profile and profile.get("threshold") is not None:
        thr5 = float(profile["threshold"])
    rows = []
    for b in books:
        for fr, d in runs[b["key"]].items():
            if sn in d:
                rows += frame_rows(b, fr, d[sn])
    rows.sort(key=lambda r: -r["score"])
    for i, r in enumerate(rows, 1):
        r["rank"] = i
        r["above_5pct"] = r["score"] >= thr5
    safe = safe_name(q)
    with (OUT / f"{safe}.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows[:keep]:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    list_b = [r for r in rows if r.get("supported")]
    with (OUT / f"{safe}.listB.jsonl").open("w", encoding="utf-8") as fh:
        for r in list_b[:keep]:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    cdir = OUT / f"{safe}_crops"
    cdir.mkdir(parents=True, exist_ok=True)
    for old in cdir.glob("*.jpg"):
        old.unlink()
    pdirs = {b["key"]: b["pages_dir"] for b in books}
    cards = []
    for k, r in enumerate(rows[:top]):
        p = pdirs[r["book"]] / r["image"]
        save_crop(p, r, cdir / f"{k:03d}.jpg")
        r["crop"] = str(cdir / f"{k:03d}.jpg")
        t, (m0, m1) = r["text"], r["mark"]
        marked = html.escape(t[:m0]) + "<mark>" + html.escape(t[m0:m1]) + "</mark>" + html.escape(t[m1:])
        flag = "above the 5 % threshold" if r["score"] >= thr5 else "below the threshold"
        uri = p.resolve().as_uri()
        cards.append(f'<div class="c{" lo" if r["score"] < thr5 else ""}"><div class="m"><b>{k + 1}. {r["score"]:.2f}</b> ({flag}) · '
                     f'{html.escape(r["book_name"])} · frame {html.escape(r["frame"])}{" (find " + str(r["nth"]) + " of this frame)" if r.get("nth") else ""} · '
                     f'<a href="{html.escape(uri)}">{html.escape(r["image"])}</a> · line {r["bbox"]}</div>'
                     f'<img loading="lazy" src="{safe}_crops/{k:03d}.jpg">'
                     f'<div class="t">machine reading (small model): {marked}</div>'
                     f'<div class="m">form: {html.escape(r["form"])}{" (split onto the next line)" if r.get("top") == "split" else ""} · CRNN {r["crnn"]:.1f} (second line {r["crnn2"]:.1f}) · LLR e10 {r["llr"]:.1f}'
                     f'{(" · trap «" + html.escape(r["trap"]["word"]) + "»" + (" fits better - score lowered" if r["trap"]["demoted"] else " does not fit")) if r.get("trap") else ""}'
                     f'{(" · " + html.escape(r["role"])) if r.get("role") else ""}'
                     f'{" · in an index record (list B)" if r.get("supported") else ""}'
                     f'{(" · other form in the record: " + html.escape(r["alt_form"] or "")) if r.get("by_alt") else ""}</div></div>')
    per_book = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        pb = per_book[r["book"]]
        pb[0] += not r.get("nth")
        pb[1] += r["score"] >= thr5
        pb[2] += r["score"] >= thr2
    names = {b["key"]: b["name"] for b in books}
    summary = "".join(f"<li>{html.escape(names[k])}: frames {v[0]}, above the 5 % threshold - {v[1]}, above the 2 % threshold - {v[2]}</li>" for k, v in per_book.items())
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Quick search: {html.escape(q)}</title>
<style>body{{font:15px system-ui,sans-serif;margin:16px;background:#f4f4f1;color:#1b1b1b}}
.c{{background:#fff;border:1px solid #d4d4d0;border-radius:8px;padding:10px;margin:0 0 12px;max-width:1100px}}
.c.lo{{opacity:.8;border-style:dashed}}.c img{{max-width:100%;display:block;margin:6px 0}}.m{{color:#555;font-size:13px}}
.t{{font:16px Georgia,serif}}mark{{background:#ffe08a}}p,ul{{max-width:900px}}.warn{{background:#fff3cd;padding:8px 12px;border-radius:6px}}</style>
<h1>Quick search: {html.escape(q)}</h1>
<p class="warn"><b>{NOTE}</b></p>
<p>One card = one line with the surname. The best line of a film frame (both halves of the spread) comes first; other lines of the
same frame that look like the surname are cards of their own, marked "find 2 of this frame" and so on. The red box is where the small model
sees the surname. The number is the score of the line; threshold "5 % false alarms" = {thr5:.2f}, "2 % false alarms" = {thr2:.2f} ({THR_SRC}).
Showing the best {min(top, len(rows))} of {len(rows)} lines. The link opens the image file of the half-spread.</p>
<ul>{summary}</ul>
{"".join(cards)}</html>"""
    (OUT / f"{safe}.html").write_text(page, encoding="utf-8")
    # automatic half of the profiles: clusters of the machine text at the top hits that are not a form of the query
    sug = V.suggest(sn, rows[:suggest_n], forms or [sn])
    V.PROFILES.mkdir(parents=True, exist_ok=True)
    (V.PROFILES / f"{safe}.suggested.json").write_text(json.dumps(
        {"query": q, "note": "Trap candidates: texts of the small model at the best finds that do not look like forms of the query. "
                             "Look at the crops; move the real false words into traps of the profile file <query>.json.",
         "from_top": min(suggest_n, len(rows)), "run_dir": str(OUT), "clusters": sug}, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"query": q, "html": str(OUT / f"{safe}.html"), "list_b": len(list_b), "per_book": {k: {"frames": v[0], "above_5pct": v[1], "above_2pct": v[2]} for k, v in per_book.items()},
            "top": [{k: r[k] for k in ("rank", "score", "book", "frame", "image", "bbox", "text")} for r in rows[:10]]}


def write_summary(results: list[dict], books: list[dict], thr5: float, timings: list[dict]):
    js = {"note": NOTE, "threshold_5pct": thr5, "books": {b["key"]: b["name"] for b in books}, "queries": results, "timing": timings}
    (OUT / "summary.json").write_text(json.dumps(js, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = [NOTE, "", f"Threshold 5 % false alarms: {thr5:.3f}", ""]
    for r in results:
        lines.append(f"== {r['query']}  ({r['html']})")
        for k, v in r["per_book"].items():
            lines.append(f"   {k:28s} frames {v['frames']:5d}  above 5 %: {v['above_5pct']:4d}  above 2 %: {v['above_2pct']:4d}")
        for t in r["top"]:
            lines.append(f"   #{t['rank']:3d} {t['score']:7.2f} {t['book']} frame {t['frame']} {t['image']} | {t['text'][:80]}")
        lines.append("")
    (OUT / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    idx = "".join(f'<li><a href="{safe_name(r["query"])}.html">{html.escape(r["query"])}</a>: above the 5 % threshold - '
                  f'{sum(v["above_5pct"] for v in r["per_book"].values())} frames</li>' for r in results)
    (OUT / "index.html").write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Quick surname search</title>
<style>body{{font:15px system-ui,sans-serif;margin:16px;max-width:900px}}.warn{{background:#fff3cd;padding:8px 12px;border-radius:6px}}</style>
<h1>Quick surname search</h1><p class="warn"><b>{NOTE}</b></p><ul>{idx}</ul>
<p>Details per film: summary.txt</p></html>""", encoding="utf-8")


def main():
    global OUT, RUNS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--q", action="append", default=[], help="a surname (repeatable)")
    ap.add_argument("--lang", choices=tuple(langs.LANGS), default="ru",
                    help="script and language of the books: ru (default) Russian church cursive, pl Polish / Latin "
                         "cursive (see deephoard/langs.py)")
    ap.add_argument("--queries", type=Path, help="file with one surname per line (# comments)")
    ap.add_argument("--books", default="all", help="'all' or comma-separated book keys (film numbers) from books.json")
    ap.add_argument("--pages", type=Path, help="explicit folder of panel/frame images instead of books.json")
    ap.add_argument("--scan-index", type=Path, help="reuse RF-DETR boxes and CRNN scores for Russian --pages across fresh --out folders")
    ap.add_argument("--boxes", type=Path, help="line boxes jsonl for --pages ({image, lines: [{bbox}]})")
    ap.add_argument("--name", default=None, help="display name (and run key) of the --pages film")
    ap.add_argument("--key", default=None, help="run key of the --pages film: the name of its run, panel and boxes files "
                    "(default: made from --name). Give a plain ASCII key when the film name is not one")
    ap.add_argument("--segmenter", choices=("boxes", "rfdetr"), default="boxes",
                    help="rfdetr: segment --pages with the RF-DETR line detector first (runs in the RF-DETR environment)")
    ap.add_argument("--out", type=Path, default=None, help=f"output folder (default DEEPHOARD_OUT or {config.OUT.name}/ in the repository)")
    ap.add_argument("--top", type=int, default=100, help="cards per HTML page")
    ap.add_argument("--keep", type=int, default=2000, help="ranked pages kept per query jsonl")
    ap.add_argument("--max-frac", type=float, default=0.45, help="largest share of GPU memory this process may take")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--live", action="store_true", help="with --pages: keep the finds so far in live.json while the film is being read")
    ap.add_argument("--new-forms", action="store_true", help="add the extended forms page-wide (lite set: other gender, more cases, "
                    "-енко; measured: more finds on one test film, but -10 points at 2 %% false alarms on another, so off by default)")
    ap.add_argument("--no-new-forms", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--no-split", action="store_true", help="no search for surnames split across a line end")
    ap.add_argument("--no-profile", action="store_true", help="ignore profiles/<query>.json")
    ap.add_argument("--no-bind", action="store_true", help="v3 behaviour even for films with an FS index")
    ap.add_argument("--no-more", action="store_true", help="one find per frame and surname, as in version 2.4")
    ap.add_argument("--alt-margin", type=float, default=2.0, help="margin of the in-record alternative forms (2 = default; "
                    "3 = conservative: no loss at 2 %% false alarms on an independent film)")
    ap.add_argument("--order", choices=("auto", "spread", "seq"), default="auto", help="reading order of the film for the binding")
    ap.add_argument("--alt-gen", choices=("old", "new"), default="old", help="alternative-form generator ('new' = tightened, measured worse)")
    ap.add_argument("--tag", default=None, help="keep runs and reports in <out>/<tag>/ (use one tag per set of options:"
                                                 " runs are resumed per frame and query, so changed options need a new tag)")
    ap.add_argument("--crnn-batch", type=int, default=32,
                    help="lines per CTC-reader batch (masked convolutions + packed BiLSTM: same output as one line at a time)")
    ap.add_argument("--suggest-top", type=int, default=100, help="top hits used for <query>.suggested.json")
    a = ap.parse_args()
    global WEIGHTS, NOTE, THR_SRC
    lang = langs.activate(a.lang)
    WEIGHTS = lang.weights
    if lang.code != "ru":
        NOTE, THR_SRC = NOTE_OTHER, f"set on the --lang {lang.code} tests, docs/languages.md"
    if a.out:
        OUT = a.out
        RUNS = OUT / "runs"
    qs = list(a.q)
    if a.queries:
        qs += [x.strip() for x in a.queries.read_text(encoding="utf-8-sig").splitlines() if x.strip() and not x.startswith("#")]
    if not qs:
        ap.error("give --q or --queries")
    sns = {q: (nrm(q) if lang.code == "ru" else lang.nrm(q)) for q in qs}
    if any(not sn for sn in sns.values()):
        ap.error(f"a surname has no letters of --lang {lang.code}: {[q for q, sn in sns.items() if not sn]}")
    # fail before the long line detection, not after it
    if not a.report_only and lang.code == "ru" and not config.E10.exists():
        sys.exit(f"recogniser not found: {config.E10}\nthe e10 weights are not public: ask the author in Telegram (https://t.me/Stenford), then put the model folder there or set DEEPHOARD_E10")
    if not a.report_only and lang.reader == "kraken":
        check_kraken(lang)
    if not a.report_only and lang.code != "ru" and not (lang.verifier and lang.verifier.exists()):
        sys.exit(f"recogniser for --lang {lang.code} not found: {lang.verifier} (python tools/get_lang_models.py {lang.code})")
    scan_index = None
    if a.scan_index:
        if lang.code != "ru" or not a.pages or not a.out or a.report_only or a.tag or OUT.exists():
            ap.error("--scan-index requires Russian --pages, a fresh --out and no --report-only or --tag")
        from .scan_index import ScanIndex
        scan_index = ScanIndex(a.scan_index, CRNN_CKPT, a.crnn_batch, DEVICE)
    if a.pages:
        boxes = a.boxes
        if a.segmenter == "rfdetr":
            # a folder of whole film frames (two pages each) is first cut into half-page panels (panels.make_frame:
            # CLAHE, 4.5 % overlap, 1600 px wide); a folder of *_L/*_R panels is used as is.
            # Then RF-DETR (Kansallisarkisto text-line model via nafrec, RF-DETR environment, resumable) finds the lines.
            ims = sorted(p for p in a.pages.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
            tag = safe_name(a.key or a.name or a.pages.name)
            if ims and not all(re.search(r"_[LRF]$", p.stem) for p in ims):
                from concurrent.futures import ProcessPoolExecutor

                from .panels import make_frame, panel_done
                pdir = OUT / "panels" / tag
                pdir.mkdir(parents=True, exist_ok=True)
                todo = [(p, pdir, ("auto",)) for p in ims if not panel_done(pdir, p.stem)]
                print(f"cutting {len(todo)} frames into panels -> {pdir}", flush=True)
                with ProcessPoolExecutor(max_workers=6) as ex:
                    list(ex.map(make_frame, todo, chunksize=4))
                a.pages = pdir
            boxes = OUT / "rfdetr_boxes" / f"{tag}.jsonl"
            boxes.parent.mkdir(parents=True, exist_ok=True)
            py = config.RFDETR_PYTHON
            if not py.exists():
                sys.exit(f"python of the RF-DETR environment not found: {py} (set DEEPHOARD_RFDETR_PYTHON)")
            cmd = [str(py), "-X", "utf8", str(PKG / "segment_rfdetr.py"), "--pages", str(a.pages), "--out", str(boxes)]
            ck = config.rfdetr_ckpt()
            if ck:
                cmd += ["--ckpt", str(ck)]
            # line detection has already written its reason: our own traceback after it would push that reason out of
            # the last lines of the log, which the program shows as the error
            try:
                if scan_index:
                    scan_index.segment(cmd, a.pages, boxes, ck)
                else:
                    subprocess.run(cmd, check=True)
            except subprocess.CalledProcessError as e:
                sys.exit(e.returncode or 1)
        if boxes is None:
            ap.error("--pages needs --boxes (or --segmenter rfdetr)")
        books = [{"key": safe_name(a.key or a.name) if a.key or a.name else book_key(str(a.pages), str(boxes) if a.segmenter == "boxes" else None),
                  "name": a.name or a.pages.name, "pages_dir": a.pages.resolve(), "boxes": Path(boxes)}]
    else:
        books = load_books(a.books)
    post_root = None
    if lang.reader == "kraken" and not a.report_only:
        base_out = OUT
        for b in books:
            b["post_dir"] = kraken_posteriors(lang, b["key"], b["pages_dir"], b["boxes"], base_out)
        post_root = books[0]["post_dir"].parent if books else None
    if a.tag:
        OUT = OUT / safe_name(a.tag)
        RUNS = OUT / "runs"
    OUT.mkdir(parents=True, exist_ok=True)
    w = json.loads(WEIGHTS.read_text(encoding="utf-8"))
    thr5, thr2 = float(w["threshold_5pct"]), float(w["threshold_2pct"])
    profiles = {} if a.no_profile else {sn: V.load_profile(sn, q) for q, sn in sns.items()}
    profiles = {k: v for k, v in profiles.items() if v}
    for sn, pr in profiles.items():
        print(f"profile {sn}: variants {pr['variants']}, traps {len(pr['traps'])}, threshold {pr['threshold']}, mode {pr['trap_mode']}", flush=True)
    (OUT / "options.json").write_text(json.dumps({"new_forms": a.new_forms and not a.no_new_forms, "split": not a.no_split,
                                                  "bind": not a.no_bind, "more": not a.no_more, "alt_margin": a.alt_margin, "order": a.order, "alt_gen": a.alt_gen,
                                                  "profiles": profiles, "weights": WEIGHTS.name, "lang": lang.code},
                                                 ensure_ascii=False, indent=1), encoding="utf-8")
    timings = []
    fs = None
    if not a.report_only:
        fs = FastSearch(max_frac=a.max_frac, crnn_batch=a.crnn_batch, new_forms=a.new_forms and not a.no_new_forms, split=not a.no_split, profiles=profiles,
                        bind=not a.no_bind, alt_margin=a.alt_margin, order=a.order, alt_gen=a.alt_gen,
                        lang=lang, post_root=post_root, more=not a.no_more)
        fs.scan_index = scan_index
        own = {sn: pr["threshold"] for sn, pr in profiles.items() if pr.get("threshold") is not None}
        thr = {q: float(own.get(sn, thr5)) for q, sn in sns.items()}
        for b in books:
            fs.post_dir = b.get("post_dir")
            frames = frames_from_boxes(b["boxes"])
            timings.append(run_book(fs, b["key"], b["pages_dir"], frames, sorted(set(sns.values())), b["name"],
                                    LiveFinds(b, sns, thr, thr5, thr2, a.top) if a.live and a.pages else None))
    runs = {b["key"]: load_run(b["key"]) for b in books}
    results = [write_query(q, sn, books, runs, thr5, thr2, a.top, a.keep, profiles.get(sn),
                           V.forms_for(sn, profiles.get(sn, {}).get("variants", []), a.new_forms and not a.no_new_forms), a.suggest_top)
               for q, sn in sns.items()]
    write_summary(results, books, thr5, timings)
    if a.live:
        LiveFinds.clear()
    for r in results:
        n5 = sum(v["above_5pct"] for v in r["per_book"].values())
        print(f"query {r['query']}: above 5 % threshold {n5} frames -> {r['html']}", flush=True)


if __name__ == "__main__":
    main()
