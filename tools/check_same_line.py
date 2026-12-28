#!/usr/bin/env python3
"""Every place of a surname on a line is found, not only the best one. No models needed, a few seconds on the CPU.

    python tools/check_same_line.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402

from deephoard import search as S  # noqa: E402
from deephoard import v3core as V  # noqa: E402

LETTERS = "абвгдежзийклмнопрстуфхцчшщъыьэюя"
C2I = {c: i for i, c in enumerate(sorted(set(LETTERS + LETTERS.upper() + "ѣѳі -")), 1)}
WORD = "бектерь"


def reading(text, frames=200):
    """What the small reader gives for a line it reads without doubt: a letter, a blank, a letter ..."""
    z = torch.full((frames, len(C2I) + 1), -9.0)
    z[:, 0] = 0
    for n, ch in enumerate(text):
        z[2 * n + 1, :] = -9.0
        z[2 * n + 1, C2I[ch]] = 0
    return z


def places(*lines):
    fs = S.FastSearch.__new__(S.FastSearch)
    fs.C, fs.kw_chunk, fs.more, fs._more = len(C2I) + 1, 7, True, {}      # 7: the forms take several chunks
    forms = V.forms_for(WORD, [], True)
    fs.kws = lambda sns: [(WORD, f, V.ext_of(f, C2I)) for f in forms if sns]
    meta = [{"image": "p.jpg", "bbox": [10, 100 * i, 1590, 100 * i + 60], "sx": 1.0} for i in range(len(lines))]
    first = fs.keyword_pass(torch.stack([reading(t) for t in lines]), [WORD])[WORD]
    keep, _bg, _n = fs.more_lines(WORD, [(first[1], (first[2], first[3]))], meta)
    return sorted([(first[1], first[2])] + [(c[1], c[2]) for c in keep])


def expected(*lines):
    return sorted((i, 2 * p + 1) for i, t in enumerate(lines) for p in range(len(t)) if t.startswith(WORD, p))


CASES = {
    "two columns in one line box": ("деревни бектерь иванъ деревни бектерь петръ", "другая строка"),
    "three times on one line": ("бектерь бектерь деревня бектерь", "другая строка"),
    "one line on the page": ("деревни бектерь иванъ деревни бектерь",),
    "on one line twice and on another": ("деревни бектерь иванъ бектерь", "деревни бектерь"),
    "eight lines, two on each": ("деревни бектерь иванъ бектерь",) * 8,
    "once": ("деревни бектерь иванъ", "другая строка"),
}
bad = 0
for name, lines in CASES.items():
    got, want = places(*lines), expected(*lines)
    bad += got != want
    print(f"{'ok ' if got == want else 'BAD'} {name}: {len(got)} of {len(want)}")
d = {"image": "p.jpg", "bbox": [10, 0, 1590, 60], "span_x": [20, 90], "score": 3.0}
rows = S.frame_rows({"key": "b", "name": "b"}, "p", {**d, "more": [{**d, "span_x": [600, 690]}, {**d, "span_x": [900, 990]},
                    {**d, "bbox": [10, 100, 1590, 160]}, {**d, "bbox": [10, 100, 1590, 160], "span_x": [600, 690]}]})
ids = [r.get("mid", "p.jpg") for r in rows]
ok = len(set(ids)) == len(ids) and ids[3] == "p.jpg#10,100"      # the first find of another line keeps the key of version 2.6
bad += not ok
print(f"{'ok ' if ok else 'BAD'} every find has a mark of its own")
# many likenesses on the frame and no sure find: only a twin on the line of the first find stays
T5, T2 = 0.28, 1.49
first = {"image": "p.jpg", "bbox": [10, 0, 1590, 60], "score": 1.3, "crnn": -3.1}
twin = {**first, "score": 1.2, "crnn": -3.4}
other, far, weak = {**twin, "bbox": [10, 100, 1590, 160]}, {**twin, "crnn": -4.2}, {**twin, "score": 0.2}
THIN = {
    "a twin on the line of the first find stays": (first, [twin, other, far, weak], [twin]),
    "a weak first find keeps nothing": ({**first, "score": 0.2}, [twin], []),
}
for name, (one, more, want) in THIN.items():
    got = S.thin_more({**one, "more": more}, 5, T5, T2)
    bad += got != want
    print(f"{'ok ' if got == want else 'BAD'} {name}")
few = S.thin_more({**first, "more": [{**twin, "score": -2.0}]}, 3, T5, T2)
sure = S.thin_more({**first, "more": [{**twin, "score": 1.6, "bbox": [10, 100, 1590, 160]}, {**twin, "score": -2.0}]}, 9, T5, T2)
ok = len(few) == 1 and len(sure) == 2
bad += not ok
print(f"{'ok ' if ok else 'BAD'} few such lines, or a sure find on the frame: all the finds stay, as before")
sys.exit(1 if bad else 0)
