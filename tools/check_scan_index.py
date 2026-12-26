"""Offline smoke tests for the query-independent scan index.

Run from the checkout with python -m tools.check_scan_index.
"""
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from deephoard.scan_index import ScanIndex


def check(root):
    pages = root / "pages"
    pages.mkdir()
    frame = pages / "a.jpg"
    frame.write_bytes(b"first")
    ck = root / "checkpoint"
    ck.write_bytes(b"weights")
    boxes = root / "boxes.jsonl"

    def index(batch=32):
        return ScanIndex(root / "index", ck, batch, "cpu")

    def segment(expect_hit):
        instance = index()
        cmd = [sys.executable, "-c",
               'from pathlib import Path; import sys; Path(sys.argv[1]).write_text(\'{"image":"a.jpg"}\')',
               str(boxes)]
        instance.segment(cmd, pages, boxes, ck)
        assert instance.stats["segmentation_hit"] == expect_hit
        assert boxes.read_text() == '{"image":"a.jpg"}'
        boxes.unlink()

    segment(False)
    segment(True)
    frame.write_bytes(b"other")
    segment(False)
    ck.write_bytes(b"updated")
    segment(False)
    with patch.dict(os.environ, DEEPHOARD_DEVICE="cpu"):
        segment(False)
        segment(True)

    arrays = [np.zeros((128, 40), np.float32)]
    expected = torch.arange(18, dtype=torch.float32).reshape(1, 2, 9)
    first = index()
    first.crnn(arrays, lambda _: (expected, [2]))
    values, lengths = index().crnn(arrays, None)
    assert torch.equal(expected, values) and lengths == [2]
    assert first.reader != index(1).reader
    with patch.dict(os.environ, PYTORCH_TEST_FLAG="1"):
        assert first.reader != index().reader
    path = next((root / "index" / "crnn").iterdir())
    path.write_bytes(b"truncated")
    repaired = index()
    repaired.crnn(arrays, lambda _: (expected, [2]))
    assert repaired.stats["crnn_misses"] == 1
    arrays[0][0, 0] = 1
    first.crnn(arrays, lambda _: (expected, [2]))
    assert first.stats["crnn_misses"] == 2
    ck.write_bytes(b"changed")
    assert first.reader != index().reader


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory, patch.dict(
        os.environ, DEEPHOARD_DEVICE="gpu", PYTORCH_TEST_FLAG="0"
    ):
        check(Path(directory))
    print("Scan index tests passed")
