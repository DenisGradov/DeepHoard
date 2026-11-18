"""Binding of FamilySearch index records to bands of line boxes on the page (v4, Task 1).

Inputs per frame: the zero-shot CRNN log-posteriors of every line (the v3 cache) and the index records of the
frame (type, date, persons with roles).

1. Anchors of a record: stems of every name word of its persons (given name, patronymic, surname; a stem = the
   normalised word minus its last 1-2 letters, so case endings do not matter), the day number and the month
   name of the event date. One CTC keyword Viterbi pass (the v3 keyword pass: free start, free end) scores every
   stem on every line -> S (stems x lines, log-prob <= 0).
2. Evidence that stem w is on line l: ev = sigmoid((S / len(w) - c0) / kappa). Rarity weight of w on this page:
   idf = log(N / max(1, sum_l ev)) / log(N) in [0, 1] (a word read on every line weighs 0).
3. Positions: every line gets a page coordinate u; 'spread' = y centre (an entry runs across both pages at the
   same height), 'seq' = y centre + side * page height (left page, then right page). Slots of one median line
   height. Gain of record r at slot p = sum over its anchors of alpha_kind * idf * (max ev of that anchor within
   slots p-W..p+W).
4. Order: records sorted by event date (month, day; file order breaks ties). Dynamic programme over records
   (each placed at one slot or skipped = 'not placed'): placing costs mu, a record placed above (u not larger
   than) the previous placed record pays lambda unless the two dates are equal or missing. Skips cost nothing on
   both sides (index records absent from the page, page entries absent from the index).
5. Band of a placed record: slots p-W..p+W, cut at the midpoints to the neighbouring placed records (in u order).
   Confidence: margin = gain at p minus the best gain of the same record at slots farther than 2W+1 from p.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .textnorm import WORD, nrm

NEG = -1e4
FOLD = {"е": "еѣЕѢ", "ѣ": "еѣЕѢ", "и": "иіїИІЇ", "і": "иіїИІЇ", "ф": "фѳФѲ"}
MONTH_STEMS = {"янв": ["январ", "генвар"], "фев": ["феврал"], "мар": ["март"], "апр": ["апрел"], "май": ["мая"],
               "июн": ["июн"], "июл": ["июл"], "авг": ["август"], "сен": ["сентяб"], "окт": ["октяб"],
               "ноя": ["ноябр"], "дек": ["декаб"]}
MONTH_NUM = {k: i for i, k in enumerate(MONTH_STEMS)}
DEFAULT = {"c0": -0.6, "kappa": 0.15, "W": 3, "mu": 0.8, "lam": 1.5, "a_name": 1.0, "a_sur": 1.0, "a_date": 0.5}


def stem(w: str) -> str:
    w = nrm(w)
    if len(w) >= 7:
        return w[:-2]
    if len(w) >= 5:
        return w[:-1]
    return w


def classes(ch, c2i):
    alts = FOLD.get(ch.lower(), ch.lower() + ch.upper())
    return sorted({c2i[c] for c in alts if c in c2i})


def ext_of(s, c2i):
    cls = [classes(ch, c2i) for ch in s]
    if any(not c for c in cls):
        return None
    ext = []
    for j, c in enumerate(cls):
        if j:
            ext.append([0])
        ext.append(c)
    return ext


def viterbi_best(Z, ext_list, C, dev):
    """Keyword Viterbi (as ctc.viterbi_lines, score only): best score of each keyword anywhere in each line.
    Z: L x T x C (padded with NEG). -> L x K."""
    L, T, _ = Z.shape
    Zp = torch.cat([Z, torch.full((L, T, 1), NEG, device=dev)], -1)
    Kk = len(ext_list)
    S = max(len(e) for e in ext_list)
    A = max(len(c) for e in ext_list for c in e)
    idx = torch.full((Kk, S, A), C, dtype=torch.long)
    skip = torch.zeros((Kk, S), dtype=torch.bool)
    last = torch.zeros(Kk, dtype=torch.long)
    for k, e in enumerate(ext_list):
        last[k] = len(e) - 1
        for j, c in enumerate(e):
            idx[k, j, :len(c)] = torch.tensor(c)
            skip[k, j] = j >= 2 and c != [0] and c != e[j - 2]
    idx, skip, last = idx.to(dev), skip.to(dev), last.to(dev)
    flat = idx.view(-1)
    delta = torch.full((L, Kk, S), NEG, device=dev)
    end = torch.full((L, Kk), NEG, device=dev)
    g = last.view(1, Kk, 1).expand(L, Kk, 1)
    negs = torch.full_like(delta, NEG)
    for t in range(T):
        mv = negs.clone()
        mv[:, :, 1:] = delta[:, :, :-1]
        sk = negs.clone()
        sk[:, :, 2:] = delta[:, :, :-2]
        sk = torch.where(skip[None], sk, negs)
        best = torch.maximum(torch.maximum(delta, mv), sk)
        best[:, :, 0] = torch.clamp(best[:, :, 0], min=0.0)
        delta = best + Zp[:, t][:, flat].view(L, Kk, S, A).max(-1).values
        end = torch.maximum(end, delta.gather(2, g).squeeze(2))
    return end


def score_stems(lines, stems, c2i, C, dev="cpu", chunk=256):
    """-> np.array (len(stems) x len(lines)) of keyword scores (NEG where the stem has no CTC classes)."""
    out = np.full((len(stems), len(lines)), NEG, dtype=np.float32)
    if not lines or not stems:
        return out
    T = max(l["lp"].shape[0] for l in lines)
    Cc = lines[0]["lp"].shape[1]
    Z = torch.full((len(lines), T, Cc), NEG)
    for i, l in enumerate(lines):
        Z[i, :l["lp"].shape[0]] = l["lp"].float()
    Z = Z.to(dev)
    ok = [(k, e) for k, s in enumerate(stems) for e in [ext_of(s, c2i)] if e]
    for c0 in range(0, len(ok), chunk):
        ch = ok[c0:c0 + chunk]
        end = viterbi_best(Z, [e for _, e in ch], C, dev).cpu().numpy()
        for j, (k, _) in enumerate(ch):
            out[k] = end[:, j]
    return out


def date_key(rec):
    d = rec.get("date") or [None, None, None]
    try:
        return (MONTH_NUM[(d[1] or "").lower()[:3]], int(d[0]))
    except (KeyError, TypeError, ValueError):
        return None


def anchors(rec, hide=frozenset()):
    """-> list of (kind, [stems]) ; kind in name / sur / date. Words equal (nrm) to a hidden surname are dropped."""
    out, seen = [], set()
    for name, _role in rec["persons"]:
        toks = [nrm(x) for x in WORD.findall(name or "") if len(x) >= 2]
        for k, t in enumerate(toks):
            if t in hide:
                continue
            kind = "sur" if (len(toks) >= 2 and k == len(toks) - 1) else "name"
            st = stem(t)
            if len(st) < 3 or st in seen:
                continue
            seen.add(st)
            out.append((kind, [st]))
    d = rec.get("date") or [None, None, None]
    if d[0] and str(d[0]).isdigit():
        out.append(("date", [str(int(d[0]))]))
    m = (d[1] or "").lower()[:3]
    if m in MONTH_STEMS:
        out.append(("date", MONTH_STEMS[m]))
    return out


def frame_stems(recs):
    st = set()
    for r in recs:
        for _k, ss in anchors(r):
            st.update(ss)
        for name, _ in r["persons"]:  # full surname tokens too (for hiding / Task 2)
            pass
    return sorted(st)


def geometry(lines, mode):
    side = np.array([0 if l["image"].endswith("_L.jpg") else 1 for l in lines])
    y0 = np.array([l["bbox"][1] for l in lines], float)
    y1 = np.array([l["bbox"][3] for l in lines], float)
    h = float(np.median(y1 - y0)) if len(lines) else 1.0
    yc = (y0 + y1) / 2
    if mode == "spread":
        u = yc
    else:
        u = yc + side * (y1.max() + h)
    slot = np.floor(u / h).astype(int)
    return {"side": side, "u": u, "slot": slot, "h": h, "P": int(slot.max()) + 1 if len(lines) else 1}


def evidence(S, stems_len, prm):
    c = S / np.maximum(1, stems_len)[:, None]
    ev = 1.0 / (1.0 + np.exp(-(c - prm["c0"]) / prm["kappa"]))
    ev[S <= NEG / 2] = 0.0
    return ev


def bind_frame(lines, recs, S_by_stem, mode, prm, hide_for=None):
    """S_by_stem: stem -> np.array over lines (keyword scores). hide_for: {record index: set of hidden words}.
    -> (objective, [per record dict])"""
    N = len(lines)
    G = geometry(lines, mode)
    P, W = G["P"], int(prm["W"])
    # per anchor-group window maxima, cached by stem tuple
    cache = {}
    logN = math.log(max(N, 2))

    def group(ss):
        key = tuple(ss)
        if key not in cache:
            ev = np.max(np.stack([S_by_stem[s] for s in ss]), 0)
            ev = evidence(ev[None], np.array([len(ss[0])]), prm)[0]
            idf = min(1.0, max(0.0, math.log(N / max(1.0, float(ev.sum()))) / logN))
            m = np.zeros(P)
            np.maximum.at(m, G["slot"], ev)
            wm = np.zeros(P)
            for d in range(-W, W + 1):
                sh = np.roll(m, d)
                if d > 0:
                    sh[:d] = 0
                elif d < 0:
                    sh[d:] = 0
                wm = np.maximum(wm, sh)
            cache[key] = (idf, wm)
        return cache[key]

    alpha = {"name": prm["a_name"], "sur": prm["a_sur"], "date": prm["a_date"]}
    order = sorted(range(len(recs)), key=lambda i: (date_key(recs[i]) is None, date_key(recs[i]) or (0, 0), i))
    R = len(order)
    E = np.zeros((R, P))
    nanch = []
    for a, i in enumerate(order):
        hid = (hide_for or {}).get(i, frozenset())
        an = [x for x in anchors(recs[i], hid) if all(s in S_by_stem for s in x[1])]
        nanch.append(len(an))
        for kind, ss in an:
            idf, wm = group(ss)
            E[a] += alpha[kind] * idf * wm
    keys = [date_key(recs[i]) for i in order]
    mu, lam = prm["mu"], prm["lam"]
    best = np.full((R, P), -np.inf)
    back = [[None] * P for _ in range(R)]
    for a in range(R):
        cand = np.zeros(P)  # nothing placed before
        src = [None] * P
        for b in range(a):
            row = best[b]
            free = keys[a] is None or keys[b] is None or keys[a] == keys[b]
            # strictly earlier slot: prefix max over q < p
            pm = np.maximum.accumulate(row)
            is_new = row > np.concatenate([[-np.inf], pm[:-1]])
            pa = np.maximum.accumulate(np.where(is_new, np.arange(P), 0))
            before = np.concatenate([[-np.inf], pm[:-1]])
            before_arg = np.concatenate([[0], pa[:-1]])
            allmax, allarg = float(pm[-1]), int(pa[-1])
            alt = allmax - (0.0 if free else lam)
            v = np.where(before >= alt, before, alt)
            varg = np.where(before >= alt, before_arg, allarg)
            upd = v > cand
            for p in np.nonzero(upd)[0]:
                src[p] = (b, int(varg[p]))
            cand = np.where(upd, v, cand)
        best[a] = cand + E[a] - mu
        back[a] = src
    # end: best over all (a, p) or nothing
    placed = {}
    obj = 0.0
    if R:
        a, p = np.unravel_index(int(np.argmax(best)), best.shape)
        if best[a, p] > 0:
            obj = float(best[a, p])
            cur = (int(a), int(p))
            while cur is not None:
                placed[cur[0]] = cur[1]
                cur = back[cur[0]][cur[1]]
    # order violations of the chosen chain (date order vs slot order), for the per-film reading-order choice
    viol, prev = 0, None
    for a in sorted(placed):
        if prev is not None:
            free = keys[a] is None or keys[prev] is None or keys[a] == keys[prev]
            if not free and placed[a] <= placed[prev]:
                viol += 1
        prev = a
    G["viol"], G["n_placed"] = viol, len(placed)
    # bands
    cen = sorted((p, a) for a, p in placed.items())
    out = [None] * len(recs)
    slot = G["slot"]
    for k, (p, a) in enumerate(cen):
        lo, hi = p - W, p + W
        if k > 0:
            lo = max(lo, int(math.floor((cen[k - 1][0] + p) / 2)) + 1)
        if k + 1 < len(cen):
            hi = min(hi, int(math.floor((p + cen[k + 1][0]) / 2)))
        lo = min(lo, p)
        hi = max(hi, p)
        far = np.abs(np.arange(P) - p) > 2 * W + 1
        margin = float(E[a, p] - (E[a][far].max() if far.any() else 0.0))
        out[order[a]] = {"placed": True, "slot": int(p), "lo": int(lo), "hi": int(hi), "gain": round(float(E[a, p]), 3),
                         "margin": round(margin, 3), "n_anchor": nanch[a],
                         "lines": [int(l) for l in np.nonzero((slot >= lo) & (slot <= hi))[0]],
                         "prev": order[cen[k - 1][1]] if k > 0 else None, "next": order[cen[k + 1][1]] if k + 1 < len(cen) else None}
    for a, i in enumerate(order):
        if out[i] is None:
            out[i] = {"placed": False, "n_anchor": nanch[a], "best_gain": round(float(E[a].max()) if P else 0.0, 3)}
    return obj, out, G
