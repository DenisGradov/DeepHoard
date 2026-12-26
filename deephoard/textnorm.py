"""Word normalisation and the basic case forms of an indexed surname (the v2/v3 query forms)."""
from __future__ import annotations

import re
from pathlib import Path

MODERN = str.maketrans({"ѣ": "е", "і": "и", "ї": "и", "ѳ": "ф", "ѵ": "и", "ё": "е", "є": "е", "ґ": "г"})
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
VOW = set("аеиоуыэюя")


def nrm(w: str) -> str:
    """Lower case, modern letters, no final ъ."""
    w = w.lower().translate(MODERN)
    return w[:-1] if w.endswith("ъ") else w


def forms(t: str) -> list[str]:
    """Plausible case forms of an indexed name word (the index is roughly nominative)."""
    out = {t}
    if t[-1] not in VOW and t[-1] not in "йь":
        out |= {t + s for s in ("а", "у", "ом", "ым", "е", "ы", "ой", "ою", "ых")}
    if t.endswith("а"):
        out |= {t[:-1] + s for s in ("ы", "у", "ой", "ою", "е", "и")}
    if t.endswith("я"):
        out |= {t[:-1] + s for s in ("и", "ю", "ей", "ею", "е")}
    if t.endswith("ий"):
        out |= {t[:-2] + s for s in ("ия", "ию", "ием", "ии", "ого", "аго", "ому")}
    elif t.endswith("й"):
        out |= {t[:-1] + s for s in ("я", "ю", "ем")}
    if t.endswith("ь"):
        out |= {t[:-1] + s for s in ("я", "ю", "ем", "и")}
    if t.endswith("о"):
        out |= {t[:-1] + s for s in ("а", "у", "ы")}
    return list(out)


def frame_of(image: str) -> str:
    """Frame name of a panel image: file stem without the _L / _R half-page suffix."""
    return re.sub(r"_[LRF]$", "", Path(image).stem)
