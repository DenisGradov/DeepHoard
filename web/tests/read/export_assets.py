"""Small files the web reader needs next to the ONNX models (no scan data): the CTC reader's character table.

    python web/tests/read/export_assets.py [<models dir>]     (default DEEPHOARD_WEB_MODELS)

crnn_chars.json: idx2char of models/crnn_ctc_russian/best_model.pt as a list (index = class id, '' for the blank).
"""
import json
import os
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
out = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ["DEEPHOARD_WEB_MODELS"])
ck = torch.load(REPO / "models/crnn_ctc_russian/best_model.pt", map_location="cpu", weights_only=False)
i2c = {int(k): v for k, v in ck["idx2char"].items()}
C = ck["model_state_dict"]["fc.weight"].shape[0]
chars = [i2c.get(i, "") for i in range(C)]
(out / "crnn_chars.json").write_text(json.dumps(chars, ensure_ascii=False), encoding="utf-8")
print(len(chars), "classes ->", out / "crnn_chars.json")
