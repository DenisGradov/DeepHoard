"""Offline check: a batch of the large recogniser that runs out of GPU memory is halved, the scores stay the same and
later batches are made smaller. No card, models or scans needed.

Run from the checkout with python -m tools.check_dec_oom.
"""
import os
from types import SimpleNamespace

os.environ["DEEPHOARD_DEVICE"] = "cpu"

import torch  # noqa: E402

from deephoard import engine  # noqa: E402

OOM = "CUDA out of memory. Tried to allocate 358.00 MiB."


class Enc:
    def __init__(self, ids, mask, offs):
        self.input_ids, self.attention_mask, self.offs = ids, mask, offs

    def pop(self, _name):
        return self.offs


def tok(texts, **_kw):
    """One token per letter."""
    n = max(len(t) for t in texts)
    ids = torch.zeros(len(texts), n, dtype=torch.long)
    mask = torch.zeros_like(ids)
    offs = torch.zeros(len(texts), n, 2, dtype=torch.long)
    for r, t in enumerate(texts):
        for c, ch in enumerate(t):
            ids[r, c], mask[r, c] = 3 + ord(ch) % 40, 1
            offs[r, c] = torch.tensor([c, c + 1])
    return Enc(ids, mask, offs)


class Model:
    """Scores that depend only on the line and its own text; fails like a full card above `limit` cells (lines x letters)."""
    config = SimpleNamespace(decoder_start_token_id=1, pad_token_id=0)

    def __init__(self, limit=10 ** 9, error=OOM):
        self.limit, self.error, self.calls = limit, error, []

    def __call__(self, encoder_outputs, decoder_input_ids):
        cells = decoder_input_ids.numel()
        self.calls.append(cells)
        if cells > self.limit:
            raise RuntimeError(self.error)
        line = encoder_outputs.last_hidden_state.mean((1, 2))[:, None, None]
        v = torch.arange(50)[None, None, :]
        return SimpleNamespace(logits=torch.sin(decoder_input_ids[:, :, None] * 0.37 + v * 0.11 + line))


def make(model):
    e = object.__new__(engine.Engine)
    e.tok, e.model, e.dtype, e.dec_batch, e.tok_budget, e.t_dec, e.n_dec = tok, model, torch.float32, 192, 6000, 0.0, 0
    return e


def main():
    torch.manual_seed(1)
    enc = torch.randn(40, 3, 4)
    items = [(i % 40, "прізвище " * (1 + i % 7) + "Градов", 3, 9) for i in range(700)]
    want = make(Model()).score(enc, items)

    m = Model(limit=2000)
    e = make(m)
    got = e.score(enc, items)
    assert max(abs(a - b) for a, b in zip(want, got)) < 1e-4, "the scores changed"
    assert any(c > m.limit for c in m.calls), "the test never ran out of memory"
    assert e.dec_batch < 192 and e.tok_budget < 6000, (e.dec_batch, e.tok_budget)
    m.calls.clear()
    assert e.score(enc, items) == got and all(c <= m.limit for c in m.calls), "a later call ran out of memory again"

    for model, n in ((Model(limit=0), 1), (Model(limit=0, error="CUDA error: device-side assert"), 2)):
        try:                                           # one line that does not fit, and an error that is not memory
            make(model).score(enc, items[:n])
        except RuntimeError as err:
            assert len(model.calls) == 1 and str(err) == model.error
        else:
            raise AssertionError("no error")
    print("check_dec_oom: all passed")


if __name__ == "__main__":
    main()
