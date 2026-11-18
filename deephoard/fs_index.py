"""Reader of a FamilySearch index of one film, as used by the v4 record binding.

DeepHoard does not download the index; it reads files you put into config.FS_INDEX (DEEPHOARD_FS_INDEX):

    <film>.jsonl       one index record per line:
                       {"id": ..., "type": ..., "ark": "<image ark>", "date": [day, month, year], "age": ...,
                        "persons": [[full name, role], ...]}
                       (day / month / year as written in the index; the month is matched by its first three
                       letters against Russian month names: янв, фев, мар, ... дек; other values are ignored)
    <film>_arks.json   {"<image ark>": "<frame name>"}: maps the record's image to the frame name, which is the
                       file stem of the film frame (for example "004001234_00026"; half-page panels are named
                       <frame>_L.jpg / <frame>_R.jpg)

If <film>_arks.json is missing, a record may carry its frame name directly in a "frame" field.
"""
from __future__ import annotations

import json
from collections import defaultdict

from . import config


def by_frame(dgs: str) -> dict[str, list[dict]]:
    """frame name -> index records of that frame. Raises OSError when the film has no index files."""
    d = config.FS_INDEX
    arks_f = d / f"{dgs}_arks.json"
    arks = json.loads(arks_f.read_text(encoding="utf-8")) if arks_f.exists() else None
    out = defaultdict(list)
    for l in (d / f"{dgs}.jsonl").open(encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        if arks is not None:
            if r.get("ark") in arks and arks[r["ark"]]:
                out[arks[r["ark"]]].append(r)
        elif r.get("frame"):
            out[r["frame"]].append(r)
    return out
