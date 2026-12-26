"""v3 building blocks of the search (no I/O except the profile loader).

- forms_for(sn, variants, new): keyword forms (forms.new_forms_lite / new_forms or textnorm.forms) + profile
  variants, optional final ъ;
- split search: a surname begun at the end of line i and finished at the start of the next line of the same panel
  (x-overlap, small vertical gap); end-anchored Viterbi of the prefix on the last WIN frames of line i (trailing
  blank / hyphen / blank allowed) + start-anchored Viterbi of the suffix on the first WIN frames of line j
  (time-reversed pass); both parts >= 2 letters;
- traps: the CTC keyword score of each trap form in a window around the query's span on the same line;
- stitched(): line i + head of line j glued into one image for the recogniser's LLR of a split candidate;
- suggest(): clusters of the machine text at the top hits that are not a form of the query (trap candidates);
- crnn_exact(): batched CTC reader forward that equals the one-line-at-a-time forward.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict

import torch
from PIL import Image

from . import config, langs
from .ctc import classes, emissions, run_steps, viterbi_lines
from .forms import new_forms, new_forms_lite
from .textnorm import forms as old_forms

NEG = -1e4
FL = -60.0
WIN = 120
HY = "-\u2013\u2014=¬"
MINP = 2
VOW = set("аеиоуыэюя")
PROFILES = config.PROFILES


def nrm_word(w: str) -> str:
    if langs.ACTIVE.code != "ru":
        return langs.ACTIVE.nrm(w)
    w = w.lower().replace("ё", "е").replace("є", "е").replace("ґ", "г").replace("ѣ", "е").replace("і", "и").replace("ї", "и").replace("ѳ", "ф").replace("ѵ", "и")
    w = re.sub(r"[^а-я]", "", w)
    return w[:-1] if w.endswith("ъ") else w


def with_hard_sign(fs) -> list[str]:
    if langs.ACTIVE.code != "ru":
        return sorted(f for f in set(fs) if len(f) >= 2)
    out = set()
    for f in fs:
        if len(f) < 2:
            continue
        out.add(f)
        if f[-1] not in VOW and f[-1] not in "йь":
            out.add(f + "ъ")
    return sorted(out)


def forms_for(sn: str, variants=(), new=False) -> list[str]:
    """new: False = v2 forms (textnorm.forms), True / 'lite' = forms.new_forms_lite, 'full' = forms.new_forms."""
    lg = langs.ACTIVE
    if lg.forms:  # other languages: their own case forms; --new-forms is a Russian option
        fs = set(lg.forms(sn))
        for v in list(variants) + lg.variants(sn):
            v = nrm_word(v)
            if v:
                fs |= set(lg.forms(v))
        return with_hard_sign(fs)
    fn = old_forms if not new else (new_forms if new == "full" else new_forms_lite)
    fs = set(fn(sn))
    for v in variants:
        v = nrm_word(v)
        if v:
            fs |= set(fn(v))
    return with_hard_sign(fs)


def ext_of(s, c2i):
    cls = [sorted({0} | set(classes(ch, c2i))) if ch == " " else classes(ch, c2i) for ch in s]
    if any(not c for c in cls):
        return None
    ext = []
    for j, c in enumerate(cls):
        if j:
            ext.append([0])
        ext.append(c)
    return ext


# ---------------------------------------------------------------- profiles

def load_profile(sn: str, query: str | None = None) -> dict:
    """profiles/<query or surname>.json -> {variants, traps, threshold, trap_mode}; {} if none."""
    for name in filter(None, (query, sn, sn.capitalize())):
        p = PROFILES / f"{name}.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            d.setdefault("variants", [])
            d.setdefault("traps", [])
            d.setdefault("threshold", None)
            d.setdefault("trap_mode", "demote")
            return d
    return {}


def trap_forms(traps, query_forms=()) -> list[str]:
    """Case forms of every trap. A phrase ('отъ родовъ') is kept as a phrase (space optional in the CTC pass).
    A trap form that is a substring of a query form is dropped: it would fit inside the query's own ink."""
    fs = set()
    for t in traps:
        ws = [nrm_word(w) for w in str(t).split()]
        ws = [w for w in ws if w]
        if not ws:
            continue
        head = " ".join(ws[:-1])
        wf = langs.ACTIVE.forms or new_forms
        for f in with_hard_sign(wf(ws[-1]) if len(ws[-1]) >= 3 else [ws[-1]]):
            fs.add((head + " " + f) if head else f)
    qf = {nrm_word(q) for q in query_forms}
    return sorted(f for f in fs if len(f.replace(" ", "")) >= 3 and not any(nrm_word(f) in q for q in qf))


# ---------------------------------------------------------------- anchored Viterbi (split words)

def anchored(Z, Tl, exts, Cc, dev, hy_cls):
    """End-anchored keyword Viterbi. Z: L x W x C (row r: frames 0..Tl[r]-1 valid). Returns (L x K score at frame
    Tl-1 with an optional trailing blank / hyphen / blank, start frame)."""
    L, Wn, _ = Z.shape
    Zp = torch.cat([Z, torch.full((L, Wn, 1), NEG, device=dev)], -1)
    exts = [e + [[0], hy_cls, [0]] for e in exts]
    Kk = len(exts)
    S = max(len(e) for e in exts)
    A = max(len(c) for e in exts for c in e)
    idx = torch.full((Kk, S, A), Cc, dtype=torch.long)
    skip = torch.zeros((Kk, S), dtype=torch.bool)
    last = torch.zeros(Kk, dtype=torch.long)
    for k, e in enumerate(exts):
        last[k] = len(e) - 4
        for j, c in enumerate(e):
            idx[k, j, :len(c)] = torch.tensor(c)
            skip[k, j] = j >= 2 and c != [0] and c != e[j - 2]
    emit, inv = emissions(Zp, idx, dev)
    idx, skip, last = idx.to(dev), skip.to(dev), last.to(dev)
    delta = torch.full((L, Kk, S), NEG, device=dev)
    start = torch.zeros((L, Kk, S), dtype=torch.long, device=dev)
    res = torch.full((L, Kk), NEG, device=dev)
    rst = torch.zeros((L, Kk), dtype=torch.long, device=dev)
    Tl_t = torch.tensor(Tl, device=dev)
    fin_idx = torch.stack([last, last + 1, last + 2, last + 3], 1)
    g = fin_idx.unsqueeze(0).expand(L, Kk, 4)
    tt = torch.zeros(1, dtype=torch.long, device=dev)

    def step():
        # as ctc.viterbi_lines; the end of a row is taken with a where on every frame (no "if at.any()": that
        # waited for the card on every frame, and a where with no row at its end changes nothing)
        stay, st_stay = delta, start
        mv = torch.full_like(delta, NEG)
        mv[:, :, 1:] = delta[:, :, :-1]
        st_mv = torch.zeros_like(start)
        st_mv[:, :, 1:] = start[:, :, :-1]
        sk = torch.full_like(delta, NEG)
        sk[:, :, 2:] = delta[:, :, :-2]
        sk = torch.where(skip[None], sk, torch.full_like(sk, NEG))
        st_sk = torch.zeros_like(start)
        st_sk[:, :, 2:] = start[:, :, :-2]
        cand = torch.stack([stay, mv, sk], -1)
        stc = torch.stack([st_stay, st_mv, st_sk], -1)
        best, arg = cand.max(-1)
        st_new = stc.gather(-1, arg.unsqueeze(-1)).squeeze(-1)
        fresh = best[:, :, 0] < 0.0
        best[:, :, 0] = torch.where(fresh, torch.zeros_like(best[:, :, 0]), best[:, :, 0])
        st_new[:, :, 0] = torch.where(fresh, tt.expand(L, Kk), st_new[:, :, 0])
        new = best + emit.index_select(1, tt).squeeze(1)[:, inv].view(L, Kk, S)
        at = (Tl_t - 1) == tt
        fv = new.gather(2, g)
        fs = st_new.gather(2, g)
        m, a_ = fv.max(-1)
        rst.copy_(torch.where(at[:, None], fs.gather(-1, a_.unsqueeze(-1)).squeeze(-1), rst))
        res.copy_(torch.where(at[:, None], m, res))
        delta.copy_(new)
        start.copy_(st_new)
        tt.add_(1)

    run_steps(step, Wn, dev, tt)
    return res.cpu(), rst.cpu()


def line_pairs(geo):
    """geo: [(image, bbox)] per line -> [(i, j)]: j = the nearest line below i in the same panel with x-overlap
    >= 30 % of the narrower box and a vertical gap < 0.9 line height."""
    out = []
    for i, (ima, a) in enumerate(geo):
        ax0, ay0, ax1, ay1 = a
        h = ay1 - ay0
        best = None
        for j, (imb, b) in enumerate(geo):
            if j == i or imb != ima:
                continue
            bx0, by0, bx1, by1 = b
            if by0 <= ay0:
                continue
            gap = by0 - ay1
            ov = min(ax1, bx1) - max(ax0, bx0)
            if -0.6 * h < gap < 0.9 * h and ov > 0.3 * min(ax1 - ax0, bx1 - bx0):
                if best is None or by0 < geo[best][1][1]:
                    best = j
        if best is not None:
            out.append((i, best))
    return out


def split_best(lps, pairs, sn_forms, c2i, Cc, dev, hy_cls):
    """lps: per-line log-posteriors (T_i x C, any device). -> sn -> (score, i, j, t0 in line i, t1 in line j, form, k)."""
    if not pairs:
        return {}
    ups = sorted({i for i, _ in pairs})
    los = sorted({j for _, j in pairs})
    pre_s, suf_s, plan = set(), set(), {}
    for sn, fs in sn_forms.items():
        for f in fs:
            core = f[:-1] if f.endswith("ъ") else f
            for k in range(MINP, len(core) - MINP + 1):
                pre_s.add(f[:k])
                suf_s.add(f[k:])
                plan.setdefault(sn, []).append((f, k))
    pre_l = [p for p in sorted(pre_s) if ext_of(p, c2i)]
    suf_l = [p for p in sorted(suf_s) if ext_of(p[::-1], c2i)]
    C = lps[0].shape[1]

    def windows(ids, rev):
        Z = torch.full((len(ids), WIN, C), NEG, device=dev)
        Tl = []
        for r, li in enumerate(ids):
            lp = lps[li]
            T = lp.shape[0]
            w = lp[max(0, T - WIN):] if not rev else lp[:WIN].flip(0)
            Z[r, :w.shape[0]] = w.to(dev)
            Tl.append(w.shape[0])
        return Z, Tl

    Zu, Tu = windows(ups, False)
    Zl, Tlo = windows(los, True)
    P, Ps, Sx, Ss = {}, {}, {}, {}
    for c0 in range(0, len(pre_l), 1024):
        ch = pre_l[c0:c0 + 1024]
        sc, st = anchored(Zu, Tu, [ext_of(p, c2i) for p in ch], Cc, dev, hy_cls)
        for k, p in enumerate(ch):
            P[p], Ps[p] = sc[:, k], st[:, k]
    for c0 in range(0, len(suf_l), 1024):
        ch = suf_l[c0:c0 + 1024]
        sc, st = anchored(Zl, Tlo, [ext_of(p[::-1], c2i) for p in ch], Cc, dev, hy_cls)
        for k, p in enumerate(ch):
            Sx[p], Ss[p] = sc[:, k], st[:, k]
    ui = {li: r for r, li in enumerate(ups)}
    lj = {li: r for r, li in enumerate(los)}
    pi = torch.tensor([ui[i] for i, _ in pairs])
    pj = torch.tensor([lj[j] for _, j in pairs])
    out = {}
    for sn, pl in plan.items():
        best = None
        for f, k in pl:
            p, q = f[:k], f[k:]
            if p not in P or q not in Sx:
                continue
            vals = P[p][pi] + Sx[q][pj]  # one value per line pair (first maximum kept, as the scalar loop did)
            n = int(torch.argmax(vals))
            v = float(vals[n])
            if best is None or v > best[0]:
                i, j = pairs[n]
                Ti = lps[i].shape[0]
                t0 = int(Ps[p][ui[i]]) + max(0, Ti - WIN)
                t1 = Tlo[lj[j]] - 1 - int(Ss[q][lj[j]])
                best = (v, i, j, t0, t1, f, k)
        if best:
            out[sn] = best
    return out


# ---------------------------------------------------------------- traps

def trap_ctc(lp, ta, tb, tforms, c2i, Cc, dev, pad_l=24, pad_r=48):
    """Best CTC keyword score of any trap form inside frames [ta - pad_l, tb + pad_r] of one line. -> (score, form)."""
    if not tforms:
        return FL, ""
    T = lp.shape[0]
    a, b = max(0, ta - pad_l), min(T, tb + pad_r + 1)
    Z = lp[a:b].to(dev)[None]
    kws = [(f, e) for f in tforms for e in [ext_of(f, c2i)] if e]
    best, bf = NEG, ""
    for c0 in range(0, len(kws), 1536):
        ch = kws[c0:c0 + 1536]
        end, _, _ = viterbi_lines(Z, [e for _, e in ch], Cc, dev)
        v, k = end[0].max(0)
        if float(v) > best:
            best, bf = float(v), ch[int(k)][0]
    return max(FL, best), bf


# ---------------------------------------------------------------- images

def stitched(page_i, page_j, bbox_i, bbox_j, x_end_j, tw, th):
    x0, y0, x1, y1 = bbox_i
    a = page_i.crop((max(0, x0 - 8), max(0, y0 - 8), x1 + 8, y1 + 8))
    bx0, by0, bx1, by1 = bbox_j
    b = page_j.crop((max(0, bx0 - 8), max(0, by0 - 8), int(max(bx0 + 20, min(bx1 + 8, x_end_j + 10))), by1 + 8))
    b = b.resize((max(4, int(b.width * a.height / max(1, b.height))), a.height))
    bg = a.resize((1, 1)).getpixel((0, 0))
    im = Image.new("L", (a.width + b.width, a.height), bg)
    im.paste(a, (0, 0))
    im.paste(b, (a.width, 0))
    if im.width / im.height < tw / th:
        c = Image.new("L", (int(im.height * tw / th), im.height), bg)
        c.paste(im, (0, 0))
        im = c
    return im.convert("RGB")


# ---------------------------------------------------------------- suggested traps (automatic half)

def lev(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def suggest(sn: str, hits: list[dict], forms: list[str], max_d: float = 0.34) -> list[dict]:
    """hits: [{book, frame, text, mark, crop}] = top N of a query. Cluster the greedy CTC text at the span (folded) by
    edit distance <= max_d * length (greedy leader clustering, most frequent first); drop clusters whose leader is
    within the same distance of a query form. -> [{word, members, count, pages_per_film, crops}]."""
    fset = {nrm_word(f) for f in forms}
    words = []
    for h in hits:
        t, (m0, m1) = h.get("text", ""), h.get("mark", [0, 0])
        w = nrm_word(t[m0:m1])
        if len(w) >= 2:
            words.append((w, h))
    cnt = Counter(w for w, _ in words)
    leaders = []
    for w, _n in cnt.most_common():
        for L in leaders:
            if lev(w, L["word"]) <= max_d * max(len(w), len(L["word"])):
                L["members"].add(w)
                break
        else:
            leaders.append({"word": w, "members": {w}})
    out = []
    for L in leaders:
        near_form = min((lev(L["word"], f) / max(len(f), len(L["word"])) for f in fset), default=1.0)
        if near_form <= max_d * 0.6:
            continue  # a form (or a close misreading) of the query itself
        hs = [h for w, h in words if w in L["members"]]
        pf = defaultdict(set)
        for h in hs:
            pf[h["book"]].add(h["frame"])
        out.append({"word": L["word"], "members": sorted(L["members"]), "count": len(hs),
                    "pages_per_film": {k: len(v) for k, v in sorted(pf.items())},
                    "texts": [h.get("text", "") for h in hs[:3]], "crops": [h.get("crop") for h in hs[:3]],
                    "dist_to_query": round(near_form, 2)})
    out.sort(key=lambda d: -d["count"])
    return out


# ---------------------------------------------------------------- exact batched CTC reader

@torch.no_grad()
def crnn_exact(model, x, widths):
    """Batched forward of crnn_model.CRNN that equals the one-line-at-a-time forward: before every convolution
    the columns beyond each line's own width are set to 0 (= the zero padding a single line sees at its right edge;
    max-pooling halves the width with floor, as for a single line), and the BiLSTM runs on packed sequences so the
    backward direction never sees padding. x: B x 1 x H x W (any padding), widths: per-line input widths.
    -> list of (T_i x C) log-softmax outputs."""
    w = torch.tensor(widths, device=x.device)
    h = x
    for m in model.cnn:
        if isinstance(m, torch.nn.Conv2d):
            cols = torch.arange(h.shape[3], device=x.device)
            h = h * (cols[None, :] < w[:, None]).to(h.dtype)[:, None, None, :]
        h = m(h)
        if isinstance(m, torch.nn.MaxPool2d):
            w = w // 2
    b, c, hh, ww = h.shape
    seq = h.permute(3, 0, 1, 2).reshape(ww, b, c * hh)
    lens = w.clamp(min=1).cpu()
    packed = torch.nn.utils.rnn.pack_padded_sequence(seq, lens, enforce_sorted=False)
    out, _ = model.rnn(packed)
    out, _ = torch.nn.utils.rnn.pad_packed_sequence(out)
    lp = torch.nn.functional.log_softmax(model.fc(model.lin_dropout(out)), dim=2)
    return [lp[:int(lens[j]), j] for j in range(b)]
