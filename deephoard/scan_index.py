"""Lossless, query-independent CPU cache. Use one fresh search output per query."""
import hashlib
import io
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import torch

PKG = Path(__file__).parent


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def key(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def read(path):
    try:
        with path.open("rb") as stream:
            checksum, data = stream.read(32), stream.read()
        if hashlib.sha256(data).digest() == checksum:
            return data
    except FileNotFoundError:
        pass
    return None


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(hashlib.sha256(data).digest())
            stream.write(data)
            stream.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


class ScanIndex:
    def __init__(self, root, ckpt, batch, device):
        self.root = Path(root)
        self.device = device
        self.stats = {"crnn_hits": 0, "crnn_misses": 0, "segmentation_hit": False}
        self.runtime = (platform.platform(), device, torch.__version__, torch.get_num_threads(),
                        torch.get_float32_matmul_precision(), torch.are_deterministic_algorithms_enabled(),
                        torch.cuda.get_device_name() if device == "cuda" else None,
                        {k: v for k, v in os.environ.items() if k.startswith(("PYTORCH_", "CUBLAS_", "TORCH_"))})
        self.reader = key(self.runtime, batch, digest(ckpt),
                          [digest(PKG / p) for p in ("search.py", "crnn_model.py", "v3core.py", "scan_index.py")])

    def segment(self, cmd, pages, boxes, ckpt):
        if not ckpt:
            raise ValueError("--scan-index requires a local RF-DETR checkpoint")
        # Hash the actual panel pixels (encoded files) plus the complete detector inputs.
        images = [(p.name, digest(p)) for p in sorted(pages.iterdir())
                  if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff")]
        versions = subprocess.check_output([cmd[0], "-c",
            "import importlib.metadata as m,sys; print(sys.version,sorted((p.metadata.get('Name',''),p.version) for p in m.distributions()))"],
            text=True)
        signature = key(self.runtime, versions, cmd[0], digest(PKG / "segment_rfdetr.py"), digest(ckpt),
                        os.getenv("DEEPHOARD_DEVICE"), images)
        path = self.root / "boxes" / signature
        cached = read(path)
        if cached is not None:
            boxes.write_bytes(cached)
            self.stats["segmentation_hit"] = True
            return
        subprocess.run(cmd, check=True)
        data = boxes.read_bytes()
        if sorted(json.loads(row)["image"] for row in data.splitlines()) != [name for name, _ in images]:
            raise RuntimeError("Incomplete RF-DETR output, refusing to index it")
        write(path, data)

    def crnn(self, arrs, compute):
        # The exact normalized tensors capture all crop, ordering and box changes.
        h = hashlib.sha256(self.reader.encode())
        for arr in arrs:
            h.update(str((arr.shape, arr.dtype)).encode())
            h.update(np.ascontiguousarray(arr))
        path = self.root / "crnn" / (h.hexdigest() + ".npz")
        data = read(path)
        if data is not None:
            try:
                with np.load(io.BytesIO(data), allow_pickle=False) as saved:
                    lengths = saved["lens"].tolist()
                    rows = saved["rows"]
                    valid = np.arange(max(lengths))[None, :] < np.asarray(lengths)[:, None]
                    padded = np.full((*valid.shape, rows.shape[1]), -1e4, dtype=rows.dtype)
                    padded[valid] = rows
                    z = torch.from_numpy(padded)
                self.stats["crnn_hits"] += 1
                return z.to("cpu" if self.device == "mps" else self.device), lengths
            except (BadZipFile, ValueError, KeyError, EOFError):
                pass
        self.stats["crnn_misses"] += 1
        z, lengths = compute(arrs)
        buf = io.BytesIO()
        # Preserve every class score, omitting only the constant padding.
        rows = np.concatenate([line[:n] for line, n in zip(z.detach().cpu().numpy(), lengths)])
        np.savez(buf, rows=rows, lens=lengths)
        write(path, buf.getbuffer())
        return z, lengths
