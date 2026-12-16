"""Read a Kraken recognition model (.mlmodel, e.g. McCATMuS) with plain torch: no kraken, no coremltools.

Kraken needs coremltools only to open the model file, and coremltools has no build for Windows. The network itself is
convolutions, pooling, group normalisation and LSTMs, so it is rebuilt here from the model's own description (its
"VGSL" line) and runs in the main environment on every system. The layers, the order of the weights and the scaling
of the line images follow kraken 7.1.1 (Apache-2.0, https://github.com/mittagessen/kraken: kraken/lib/vgsl,
kraken/models/_coreml.py, kraken/lib/dataset/utils.py). Anything this file does not know is an error, never a guess.

    net = load(path); net.codec: {character: [class ids]}; net.probs(line image, pad) -> classes x frames
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn


# ---------------------------------------------------------------- the file (protobuf, coremltools' Model.proto)

def _varint(b, i: int) -> tuple[int, int]:
    out = shift = 0
    while True:
        c = b[i]
        i += 1
        out |= (c & 127) << shift
        if c < 128:
            return out, i
        shift += 7


def fields(b) -> dict[int, list]:
    """One protobuf message -> {field number: [values]}: an int, or a memoryview for everything with a length."""
    b = memoryview(b)
    out: dict[int, list] = {}
    i = 0
    while i < len(b):
        key, i = _varint(b, i)
        kind = key & 7
        if kind == 0:
            v, i = _varint(b, i)
        elif kind in (1, 2, 5):
            n = 8 if kind == 1 else 4
            if kind == 2:
                n, i = _varint(b, i)
            v = b[i:i + n]
            i += n
            if len(v) != n:
                raise ValueError("the model file is cut short")
        else:
            raise ValueError("not a Core ML model file")
        out.setdefault(key >> 3, []).append(v)
    return out


def _floats(msg) -> torch.Tensor:
    """WeightParams.floatValue (packed or not)."""
    raw = b"".join(bytes(v) for v in fields(msg).get(1, []))
    if not raw:
        raise ValueError("the model keeps its weights in a form that is not supported")
    return torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy())


def _text(v) -> str:
    return bytes(v).decode("utf-8")


def read_mlmodel(path: Path) -> tuple[dict[str, str], list[tuple[str, str, dict]]]:
    """-> user metadata, [(kind, layer name, fields of the layer)] of the layers with weights, in file order."""
    model = fields(Path(path).read_bytes())
    meta = {}
    for d in model.get(2, []):                                   # description
        for m in fields(d).get(100, []):                         # metadata
            for e in fields(m).get(100, []):                     # userDefined: map<string, string>
                kv = fields(e)
                meta[_text(kv[1][0])] = _text(kv[2][0]) if 2 in kv else ""
    if 500 not in model:
        raise ValueError(f"{path}: no neural network in this file")
    layers = []
    for raw in fields(model[500][0]).get(1, []):
        f = fields(raw)
        name = _text(f[1][0])
        if 100 in f:
            layers.append(("conv", name, fields(f[100][0])))
        elif 140 in f:
            layers.append(("linear", name, fields(f[140][0])))
        elif 420 in f:
            layers.append(("lstm1", name, fields(f[420][0])))
        elif 430 in f:
            layers.append(("lstm2", name, fields(f[430][0])))
        elif 500 in f:
            c = fields(f[500][0])
            if 10 in c and _text(c[10][0]) == "groupnorm":
                layers.append(("groupnorm", name, c))
    return meta, layers


# ---------------------------------------------------------------- the layers (tensors are N x C x H x W)

class Conv(nn.Module):
    def __init__(self, cin, cout, kernel, stride, dilation, act):
        super().__init__()
        self.co = nn.Conv2d(cin, cout, kernel, stride, tuple(d * (k - 1) // 2 for k, d in zip(kernel, dilation)), dilation)
        self.act = act

    def forward(self, x):
        return self.act(self.co(x))


class Split(nn.Module):
    """S<dim>(<a>x<b>)<high>,<low>: split one dimension in two and join one part to another dimension."""

    def __init__(self, src, a, b, high, low):
        super().__init__()
        self.p = (src, a, b, high, low)

    def forward(self, x):
        src, a, b, high, low = self.p
        x = x.reshape(x.shape[:src] + (a, b) + x.shape[src + 1:])
        dest = low
        if high != src:
            dest = high
        else:
            src += 1
        perm = list(range(x.dim()))
        step = 1 if dest > src else -1
        for k in range(src, dest, step):
            perm[k], perm[k + step] = perm[k + step], perm[k]
        x = x.permute(perm)
        return x.reshape(x.shape[:dest] + (x.shape[dest] * x.shape[dest + 1],) + x.shape[dest + 2:])


class LSTM(nn.Module):
    def __init__(self, cin, hidden, both, over_y, last):
        super().__init__()
        self.layer = nn.LSTM(cin, hidden, bidirectional=both, batch_first=True)
        self.over_y, self.last = over_y, last

    def forward(self, x):
        x = x.permute(2, 0, 3, 1)                                # H x N x W x C
        if self.over_y:
            x = x.transpose(0, 2)
        s = x.shape
        o, _ = self.layer(x.reshape(-1, s[2], s[3]))
        o = o.reshape(s[0], s[1], s[2], -1)
        if self.last:
            o = o[:, :, -1:, :]
        if self.over_y:
            o = o.transpose(0, 2)
        return o.permute(1, 3, 0, 2)


class Output(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.lin = nn.Linear(cin, cout)

    def forward(self, x):
        return self.lin(x.transpose(1, 3)).transpose(1, 3)


ACT = {"s": torch.sigmoid, "t": torch.tanh, "r": torch.relu, "l": nn.Identity(), "lr": nn.LeakyReLU(), "m": nn.Softmax(dim=1)}
NAME = r"(?:\{\w+\})?"
DIM = {0: 0, 1: 2, 2: 3, 3: 1}                                   # the description counts N, H, W, C


def build(spec: str) -> tuple[tuple[int, int, int, int], nn.Sequential]:
    """The network of a VGSL description, e.g. "[1,120,0,1 Cr3,13,32 Mp2,2 S1(1x0)1,3 Lbx200 O1c110]"."""
    spec = spec.strip()
    blocks = spec[1:-1].split(" ")
    n, h, w, c = (int(v) for v in blocks[0].split(","))
    if spec[0] != "[" or spec[-1] != "]" or w != 0 or c != 1 or h < 2:
        raise ValueError(f"this kind of model is not supported: {spec}")
    size, net = (n, c, h, w), nn.Sequential()
    ch, high = c, h
    for b in blocks[1:]:
        if m := re.fullmatch(rf"C(lr|s|t|r|l|m){NAME}(\d+),(\d+),(\d+)(?:,(\d+),(\d+))?(?:,(\d+),(\d+))?", b):
            v = [int(x) if x else 1 for x in m.groups()[1:]]
            layer = Conv(ch, v[2], (v[0], v[1]), (v[3], v[4]), (v[5], v[6]), ACT[m[1]])
        elif m := re.fullmatch(rf"Mp{NAME}(\d+),(\d+)(?:,(\d+),(\d+))?", b):
            k = (int(m[1]), int(m[2]))
            layer = nn.MaxPool2d(k, (int(m[3]), int(m[4])) if m[3] else k)
        elif m := re.fullmatch(rf"Gn{NAME}(\d+)", b):
            layer = nn.GroupNorm(int(m[1]), ch)
        elif re.fullmatch(rf"Do{NAME}[\d.]*(?:,\d+)?", b):       # dropout: only in training
            continue
        elif m := re.fullmatch(rf"S{NAME}(\d)\((\d+)x(\d+)\)(\d),(\d)", b):
            src, p, q, hi, lo = (int(x) for x in m.groups())
            p, q = (-1, q) if p == 0 else (p, -1 if q == 0 else q)
            layer = Split(DIM[src], p, q, DIM[hi], DIM[lo])
        elif m := re.fullmatch(rf"L([fb])([xy])(s?){NAME}(\d+)", b):
            layer = LSTM(ch, int(m[4]), m[1] == "b", m[2] == "y", bool(m[3]))
        elif m := re.fullmatch(rf"O{NAME}1c(\d+)", b):
            layer = Output(ch, int(m[1]))
        else:
            raise ValueError(f"unknown layer {b} in the model: {spec}")
        net.append(layer)
        with torch.no_grad():                                    # the shape after this layer
            ch, high = layer(torch.zeros(1, ch, high, 256)).shape[1:3]
    if not isinstance(net[-1], Output) or high != 1:
        raise ValueError(f"not a line recognition model: {spec}")
    return size, net


# ---------------------------------------------------------------- the weights

def _put(p: nn.Parameter, t: torch.Tensor, what: str):
    if p.numel() != t.numel():
        raise ValueError(f"{what}: {t.numel()} weights in the file, {p.numel()} in the network")
    with torch.no_grad():
        p.copy_(t.view_as(p))


def _fill(layer: nn.Module, kind: str, name: str, f: dict):
    want = {Conv: "conv", Output: "linear", nn.GroupNorm: "groupnorm"}.get(type(layer)) or \
        ("lstm2" if layer.layer.bidirectional else "lstm1")
    if kind != want:
        raise ValueError(f"layer {name}: {kind} in the file, {want} in the description")
    if kind == "conv":
        if f.get(60, [0])[0]:
            raise ValueError(f"layer {name}: a transposed convolution is not supported")
        _put(layer.co.weight, _floats(f[90][0]), name)
        _put(layer.co.bias, _floats(f[91][0]), name)
    elif kind == "linear":
        _put(layer.lin.weight, _floats(f[20][0]), name)
        _put(layer.lin.bias, _floats(f[21][0]), name)
    elif kind == "groupnorm":
        _put(layer.weight, _floats(f[20][0]), name)
        _put(layer.bias, _floats(f[20][1]), name)
    else:
        for side, raw in zip(("", "_reverse"), f[20]):
            g = fields(raw)                                      # gates: input, forget, block input, output (as torch)
            for part, first in (("weight_ih", 1), ("weight_hh", 20), ("bias_hh", 40)):
                _put(getattr(layer.layer, f"{part}_l0{side}"), torch.cat([_floats(g[first + k][0]) for k in range(4)]), name)
            nn.init.zeros_(getattr(layer.layer, f"bias_ih_l0{side}"))   # the file keeps the sum of both biases


class LineReader:
    def __init__(self, path: Path, device: str = "cpu"):
        meta, stored = read_mlmodel(path)
        own = json.loads(meta.get("kraken_meta") or "{}")
        spec = meta.get("vgsl") or own.get("vgsl")
        codec = meta.get("codec") or own.get("codec")
        if not spec or not codec:
            raise ValueError(f"{path}: not a Kraken recognition model")
        self.codec: dict[str, list[int]] = json.loads(codec) if isinstance(codec, str) else codec
        self.size, self.net = build(spec)
        mine = [x for x in self.net if not isinstance(x, (nn.MaxPool2d, Split))]
        if len(mine) != len(stored):
            raise ValueError(f"{path}: {len(stored)} layers with weights in the file, {len(mine)} in the description")
        for layer, (kind, name, f) in zip(mine, stored):
            _fill(layer, kind, name, f)
        self.device = device
        self.net.to(device).eval()

    def tensor(self, im: Image.Image, pad: int) -> torch.Tensor:
        """A line as the network wants it: grey, scaled to its height, white added left and right, ink = 1."""
        im, h = im.convert("L"), self.size[2]
        im = im.resize((max(1, int(im.width * h / im.height)), h), Image.LANCZOS)
        a = np.full((h, im.width + 2 * pad), 255, dtype=np.uint8)
        a[:, pad:pad + im.width] = np.asarray(im)
        x = torch.from_numpy(a).float() / 255.0
        return (x.max() - x)[None, None]

    @torch.no_grad()
    def probs(self, x: torch.Tensor) -> np.ndarray:
        """1 x 1 x H x W -> classes x frames."""
        return self.net(x.to(self.device)).softmax(1)[0, :, 0].float().cpu().numpy()


def load(path: Path, device: str = "cpu") -> LineReader:
    return LineReader(Path(path), device)
