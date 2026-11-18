"""v4 post-pass for one frame (CPU), used by search.py for films that have a FamilySearch index on disk.

Input: the frame's CTC posteriors (one T x C tensor per line, best class = 0), line meta (image, bbox), the index
records of the frame, and the v3 result per surname ({sn: {"score", "_li", ...}}).
Steps:
  1. bind the records to bands of lines (bind_core.bind_frame, parameters data/bind_params.json tuned on one
     tuning film; reading order per film: 'spread' or 'seq' by the right-page-share rule, see r_share);
  2. for every queried surname that a record of the frame carries: alternative written forms (generator 'old' =
     alt_forms by default, measured best; 'new' = alt_forms_new, measured worse) scored only on that record's band,
     single line and split over two adjacent lines; score_v4 = max(v3 score, g(alt) - margin) (g = label-free
     CTC -> score map fitted on one test film's rows; margin 2 by default);
  3. list B flag 'supported' = the v3 span line lies in the band of a record carrying the surname and that record's
     given-name / patronymic anchors score there (support >= 0.5); list A = every hit, unchanged;
  4. role label on spreads: span on the left page -> 'indexed role side', right page -> 'godparent/surety side'.
Surnames that no record of the frame carries keep the v3 score (score_v4 = score).
"""
from __future__ import annotations

import json
import math
from collections import defaultdict

import numpy as np
import torch

from . import bind_core as B
from . import config
from . import v3core as V
from .forms import fem_to_masc, new_forms
from .textnorm import WORD, nrm
from .textnorm import forms as v2forms

FL = -60.0
G_MAP = (0.2610, 0.5272, -1.6835)  # g map fitted on test A rows (coef CTC top-1, length, constant)
GAMMA = 0.5
LV = 2.0  # penalty of the л->в variants of the 'new' generator


# ---------------------------------------------------------------- index records

def rec_surnames(rec):
    out = set()
    for name, _ in rec["persons"]:
        toks = [nrm(x) for x in WORD.findall(name or "")]
        if len(toks) >= 2 and len(toks[-1]) >= 4:
            out.add(toks[-1])
    return out


def owner_records(recs):
    """surname -> [record indices]."""
    own = defaultdict(list)
    for k, r in enumerate(recs):
        for s in rec_surnames(r):
            own[s].append(k)
    return own


# ---------------------------------------------------------------- alternative forms

def v3_forms(sn):
    vow = set("аеиоуыэюяѣ")
    fs = set()
    for f in v2forms(sn):
        fs.add(f)
        if f[-1] not in vow and f[-1] not in "йь":
            fs.add(f + "ъ")
    return sorted(fs)


def alt_forms(sn):
    """(forms.new_forms ∪ fem_to_masc) minus the v3 forms, + final ъ ('old' generator, the shipped default)."""
    vow = set("аеиоуыэюяѣ")
    base = set(v3_forms(sn))
    out = set()
    for f in set(new_forms(sn)) | set(fem_to_masc(sn)):
        for g in (f, f + "ъ") if (f and f[-1] not in vow and f[-1] not in "йь") else (f,):
            if g not in base and len(g) >= 3:
                out.add(g)
    return sorted(out)


_CONS = set("бвгджзклмнпрстфхцчшщ")
_ENDS = ("ова", "ева", "ёва", "ина", "ына", "ого", "аго", "ая", "яя", "ия", "ья", "ой", "ый", "ий", "а", "я")


def _stems_of(sn):
    return {sn[: -len(e)] for e in _ENDS if sn.endswith(e) and len(sn) - len(e) >= 3}


def alt_forms_new(sn):
    """'new' generator (measured worse, kept as an option): old forms tightened (no form shorter than 5 characters,
    no bare prefix of the surname unless it is the surname minus a case ending), plus -ий/-ій for surnames keyed
    without it, plus, at low priority (score - LV), Ukrainian в for л before a consonant. -> (forms, low forms)."""
    base = set(v3_forms(sn))
    st = _stems_of(sn)
    out = set()
    for f in alt_forms(sn):
        if len(f) < 5:
            continue
        core = f[:-1] if f.endswith("ъ") else f
        if sn.startswith(core) and core != sn and core not in st:
            continue
        out.add(f)
    for s0 in st:
        if not s0.endswith("и"):
            continue
        s1 = s0[:-1]
        for g in (s1 + "ий", s1 + "ій"):
            if len(g) >= 5 and g not in base:
                out.add(g)
    low = set()
    for f in list(out | base):
        g = "".join("в" if (c == "л" and k + 1 < len(f) and f[k + 1] in _CONS) else c for k, c in enumerate(f))
        if g != f and g not in base and g not in out and len(g) >= 5:
            low.add(g)
    return sorted(out), sorted(low)


# ---------------------------------------------------------------- binding helpers

def load_params(path=None):
    return json.loads(open(path or config.BIND_PARAMS, encoding="utf-8").read())["params"]


def r_share(lines_list, recs_list, S_list, prm):
    """Share of records whose best anchor line (idf-weighted, no window) lies on a right page, over frames."""
    nr = nt = 0
    for lines, recs, S in zip(lines_list, recs_list, S_list):
        N = len(lines)
        if N < 2:
            continue
        side = [0 if l["image"].endswith("_L.jpg") else 1 for l in lines]
        for r in recs:
            tot = np.zeros(N)
            for kind, ss in B.anchors(r):
                if kind == "date" or not all(s in S for s in ss):
                    continue
                ev = B.evidence(np.max(np.stack([S[s] for s in ss]), 0)[None], np.array([len(ss[0])]), prm)[0]
                idf = min(1.0, max(0.0, math.log(N / max(1.0, float(ev.sum()))) / math.log(N)))
                tot += idf * ev
            if tot.max() > 0.5:
                nt += 1
                nr += side[int(np.argmax(tot))]
    return nr / max(1, nt), nt


def anchor_scores(lines, recs, c2i, C):
    st = B.frame_stems(recs)
    if not st:
        return {}
    S = B.score_stems(lines, st, c2i, C)
    return {s: np.asarray(S[k], np.float32) for k, s in enumerate(st)}


def name_support(rec, band, S, prm, N, sn):
    tot = 0.0
    for kind, ss in B.anchors(rec, frozenset([sn])):
        if kind != "name" or not all(s in S for s in ss) or not band:
            continue
        ev = B.evidence(np.max(np.stack([S[s] for s in ss]), 0)[None], np.array([len(ss[0])]), prm)[0]
        idf = min(1.0, max(0.0, math.log(N / max(1.0, float(ev.sum()))) / math.log(max(N, 2))))
        tot += idf * float(ev[band].max())
    return tot


def alt_scores(lines, bands_by_sn, c2i, C, hy, gen="old"):
    """sn -> (best alternative-form score in its band, form) over single lines and adjacent line pairs."""
    plan = {sn: (alt_forms_new(sn) if gen == "new" else (alt_forms(sn), [])) for sn in bands_by_sn}
    allf = sorted({f for n, l in plan.values() for f in n + l})
    out = {sn: (FL, None) for sn in bands_by_sn}
    if not allf:
        return out
    Ssg = B.score_stems(lines, allf, c2i, C)
    fi = {f: i for i, f in enumerate(allf)}
    pairs = V.line_pairs([(l["image"], l["bbox"]) for l in lines])
    P, Sx = {}, {}
    if pairs:
        ups = sorted({i for i, _ in pairs})
        los = sorted({j for _, j in pairs})
        pre, suf = set(), set()
        for f in allf:
            core = f[:-1] if f.endswith("ъ") else f
            for k in range(V.MINP, len(core) - V.MINP + 1):
                pre.add(f[:k])
                suf.add(f[k:])
        pre = [p for p in sorted(pre) if B.ext_of(p, c2i)]
        suf = [q for q in sorted(suf) if B.ext_of(q[::-1], c2i)]

        def win(ids, rev):
            Z = torch.full((len(ids), V.WIN, C), V.NEG)
            Tl = []
            for k, li in enumerate(ids):
                lp = lines[li]["lp"]
                w = lp[max(0, lp.shape[0] - V.WIN):] if not rev else lp[:V.WIN].flip(0)
                Z[k, :w.shape[0]] = w
                Tl.append(w.shape[0])
            return Z, Tl
        Zu, Tu = win(ups, False)
        Zl, Tlo = win(los, True)
        for c0 in range(0, len(pre), 1024):
            ch = pre[c0:c0 + 1024]
            sc, _ = V.anchored(Zu, Tu, [B.ext_of(p, c2i) for p in ch], C, "cpu", hy)
            for k, p in enumerate(ch):
                P[p] = {li: float(sc[r, k]) for r, li in enumerate(ups)}
        for c0 in range(0, len(suf), 1024):
            ch = suf[c0:c0 + 1024]
            sc, _ = V.anchored(Zl, Tlo, [B.ext_of(q[::-1], c2i) for q in ch], C, "cpu", hy)
            for k, q in enumerate(ch):
                Sx[q] = {li: float(sc[r, k]) for r, li in enumerate(los)}
    for sn, band in bands_by_sn.items():
        if not band:
            continue
        bs = set(band)
        bp = [(i, j) for i, j in pairs if i in bs and j in bs]
        best, bf = FL, None
        new, low = plan[sn]
        for fs, pen in ((new, 0.0), (low, LV)):
            if not fs:
                continue
            sub = Ssg[np.ix_([fi[f] for f in fs], band)]
            i, j = np.unravel_index(int(np.argmax(sub)), sub.shape)
            if float(sub[i, j]) - pen > best:
                best, bf = float(sub[i, j]) - pen, fs[i]
            for f in fs:
                core = f[:-1] if f.endswith("ъ") else f
                for k in range(V.MINP, len(core) - V.MINP + 1):
                    p, q = f[:k], f[k:]
                    if p not in P or q not in Sx:
                        continue
                    for ii, jj in bp:
                        v = P[p][ii] + Sx[q][jj] - pen
                        if v > best:
                            best, bf = v, f"{p}-|{q}"
        out[sn] = (max(FL, best), bf)
    return out


def post_frame(lines, recs, res, mode, prm, c2i, C, hy, margin=2.0, S=None, gen="old"):
    """lines: [{"lp": T x C float tensor, "image", "bbox"}]; res: {sn: {"score": v3 score, "_li": span line}}.
    Adds score_v4, alt, alt_form, record (bound record indices), supported, side, role to each res[sn]; returns the
    binding (per record placed / lines)."""
    N = len(lines)
    if S is None:
        S = anchor_scores(lines, recs, c2i, C) if recs else {}
    side = [0 if l["image"].endswith("_L.jpg") else 1 for l in lines]
    out = []
    if recs and S:
        _o, out, _g = B.bind_frame(lines, recs, S, mode, prm)
    own = owner_records(recs) if recs else {}
    bands, line_rec = {}, {}
    for k, b in enumerate(out):
        if b["placed"]:
            for l in b["lines"]:
                line_rec.setdefault(l, []).append(k)
    for sn in res:
        ks = [k for k in own.get(sn, []) if k < len(out) and out[k]["placed"]]
        if ks:
            bands[sn] = sorted({l for k in ks for l in out[k]["lines"]})
    alts = alt_scores(lines, bands, c2i, C, hy, gen) if bands else {}
    for sn, r in res.items():
        li = r.get("_li")
        r["side"] = None if li is None else side[li]
        r["role"] = None
        if mode == "spread" and li is not None:
            r["role"] = "indexed role side" if side[li] == 0 else "godparent/surety side"
        ks = [k for k in own.get(sn, []) if k < len(out) and out[k]["placed"]]
        r["record"] = ks
        a, f = alts.get(sn, (FL, None))
        r["alt"], r["alt_form"] = round(a, 3), f
        s_alt = G_MAP[0] * max(FL, a) + G_MAP[1] * len(sn) + G_MAP[2] - margin if sn in bands else -1e9
        r["score_v4"] = round(max(r["score"], s_alt), 4)
        r["by_alt"] = bool(s_alt > r["score"])
        sup = 0.0
        if li is not None:
            for k in line_rec.get(li, []):
                if k in ks and sn in rec_surnames(recs[k]):
                    sup = max(sup, name_support(recs[k], out[k]["lines"], S, prm, N, sn))
        r["support"] = round(sup, 3)
        r["supported"] = bool(sup >= GAMMA)
    return [{"placed": b["placed"], "lines": b.get("lines")} for b in out]
