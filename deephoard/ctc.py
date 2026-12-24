"""CTC keyword scoring over the per-frame log posteriors of the small line reader.

A surname form is scored by a Viterbi pass of its character sequence (CTC topology: blanks between letters,
repeats) over any window of the line, with the frames outside the window free; every frame is normalised by its
best class, so the score is log p(best keyword path in the window) - log p(best path in the window) <= 0
(0 = the greedy reading contains the form). Letter classes are folded: upper/lower case, е/ѣ, и/і/ї, ф/ѳ (and the
foldings of the other languages, deephoard/langs.py).
"""
from __future__ import annotations

import torch

from . import config, langs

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
    emit, inv = emissions(Zp, idx, dev)
    idx, skip, last = idx.to(dev), skip.to(dev), last.to(dev)
    delta = torch.full((L, Kk, S), NEG, device=dev)
    start = torch.zeros((L, Kk, S), dtype=torch.long, device=dev)
    end = torch.full((L, Kk), NEG, device=dev)
    end_t0 = torch.zeros((L, Kk), dtype=torch.long, device=dev)
    end_t1 = torch.zeros((L, Kk), dtype=torch.long, device=dev)
    g = last.view(1, Kk, 1).expand(L, Kk, 1)
    tt = torch.zeros(1, dtype=torch.long, device=dev)          # the frame t, kept on the device and stepped there

    def step():
        """One frame of the Viterbi; writes the new state over the old one in place (fixed addresses, so that a CUDA
        graph of it can be replayed) and moves tt to the next frame."""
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
        fin = new.gather(2, g).squeeze(2)
        better = fin > end
        end_t0.copy_(torch.where(better, st_new.gather(2, g).squeeze(2), end_t0))
        end_t1.copy_(torch.where(better, tt.expand(L, Kk), end_t1))
        end.copy_(torch.where(better, fin, end))
        delta.copy_(new)
        start.copy_(st_new)
        tt.add_(1)

    run_steps(step, T, dev, tt)
    return end, end_t0, end_t1


def emissions(Zp, idx, dev):
    """The letter of a state allows a few classes (folded case, е/ѣ, и/і/ї ...); the keywords share few distinct sets
    of them. The best class of each distinct set is taken for all frames at once, so a frame step only picks its
    column: the same max over the same numbers as per keyword and state, without the K x S x A gather every step.
    Zp: L x T x (C + 1), idx: K x S x A class ids (padded with the NEG column). -> (L x T x U, K*S index into U)."""
    L, T, _ = Zp.shape
    Kk, S, A = idx.shape
    sets, inv = torch.unique(idx.view(Kk * S, A), dim=0, return_inverse=True)
    sets, inv = sets.to(dev), inv.to(dev)
    U = sets.shape[0]
    blk = max(1, min(T, (64 << 20) // max(1, L * U * A)))         # frames per block: about 256 MB of floats
    emit = torch.empty((L, T, U), dtype=Zp.dtype, device=dev)
    for t0 in range(0, T, blk):
        emit[:, t0:t0 + blk] = Zp[:, t0:t0 + blk][:, :, sets.view(-1)].view(L, -1, U, A).max(-1).values
    return emit, inv


def run_steps(step, T, dev, tt):
    """Run step() T times; step works in place on fixed tensors and moves the frame counter tt (on dev) by one.
    A frame step is ~35 tiny GPU operations: launching them, not computing them, is what takes the time (1.3 ms a
    frame whatever the number of lines). On CUDA and Intel Arc the step is recorded once as a graph and replayed for the
    other frames: the same kernels on the same numbers, one launch a frame. Elsewhere, or if recording fails, step by
    step."""
    kind = torch.device(dev).type
    if T > 1 and kind in ("cuda", "xpu") and config.CUDA_GRAPH:
        card = torch.cuda if kind == "cuda" else torch.xpu
        side = card.Stream()
        side.wait_stream(card.current_stream())
        with card.stream(side):
            step()                                             # frame 0, also the warm-up the recording needs
        card.current_stream().wait_stream(side)
        try:
            graph = torch.cuda.CUDAGraph() if kind == "cuda" else torch.xpu.XPUGraph()
            with card.graph(graph):
                step()                                         # recorded, not run
        except RuntimeError:
            graph = None
        if graph is not None:
            for _ in range(1, T):
                graph.replay()
            return
        tt.fill_(1)
        rest = range(1, T)
    else:
        rest = range(T)
    for _ in rest:
        step()
