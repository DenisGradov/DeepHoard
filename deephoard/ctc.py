"""CTC keyword scoring over the per-frame log posteriors of the small line reader.

A surname form is scored by a Viterbi pass of its character sequence (CTC topology: blanks between letters,
repeats) over any window of the line, with the frames outside the window free; every frame is normalised by its
best class, so the score is log p(best keyword path in the window) - log p(best path in the window) <= 0
(0 = the greedy reading contains the form). Letter classes are folded: upper/lower case, е/ѣ, и/і/ї, ф/ѳ (and the
foldings of the other languages, deephoard/langs.py).
"""
from __future__ import annotations

import torch

from . import langs

NEG = -1e4
FOLD = langs.FOLD_RU  # the Russian folding; the active language's is used (langs.activate)


def classes(ch, c2i):
    alts = langs.ACTIVE.fold.get(ch.lower(), ch.lower() + ch.upper())
    return sorted({c2i[c] for c in alts if c in c2i})


def viterbi_lines(Z, ext_list, C, dev):
    """Keyword Viterbi with free start and end on every line. Z: L x T x C (padded with NEG), ext_list: per keyword
    the list of allowed class ids per CTC state (letters with blank states [0] between them).
    -> (L x K best score, L x K window start frame, L x K window end frame)."""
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
    start = torch.zeros((L, Kk, S), dtype=torch.long, device=dev)
    end = torch.full((L, Kk), NEG, device=dev)
    end_t0 = torch.zeros((L, Kk), dtype=torch.long, device=dev)
    end_t1 = torch.zeros((L, Kk), dtype=torch.long, device=dev)
    g = last.view(1, Kk, 1).expand(L, Kk, 1)
    for t in range(T):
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
        st_new[:, :, 0] = torch.where(fresh, torch.full_like(st_new[:, :, 0], t), st_new[:, :, 0])
        delta = best + Zp[:, t][:, flat].view(L, Kk, S, A).max(-1).values
        start = st_new
        fin = delta.gather(2, g).squeeze(2)
        better = fin > end
        end = torch.where(better, fin, end)
        end_t0 = torch.where(better, start.gather(2, g).squeeze(2), end_t0)
        end_t1 = torch.where(better, torch.full_like(end_t1, t), end_t1)
    return end, end_t0, end_t1
