"""Languages of the search: which reader locates a surname, which recogniser verifies it, how letters fold in the
keyword pass and which case forms a surname takes.

    ru  Russian church cursive (the default; everything else in DeepHoard was built and measured on it):
        reader achimrabus/crnn-ctc-russian, recogniser e10, data/weights_v3.json
    pl  Polish and Latin cursive of the 19th - 20th century (Galician civil and church records):
        reader = a Kraken CTC model (McCATMuS, Latin-script cursive), recogniser = a Polish TrOCR,
        data/weights_pl.json

The Kraken model runs before the search with plain torch (deephoard/latin_net.py; Kraken itself is not installed)
and leaves its per-line posteriors on disk (deephoard/kraken_post.py). The search then works
on those posteriors exactly as on the CRNN's. Models for pl: python tools/get_lang_models.py pl.

One search process searches one language: activate(code) is called once by search.main and sets the letter folding
of the keyword pass and the word normalisation of profiles and traps.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import config

# ---------------------------------------------------------------- letter folding of the keyword pass
# key: a letter of a surname form; value: every class of the reader that may stand for it (case included)

FOLD_RU = {"е": "еѣЕѢ", "ѣ": "еѣЕѢ", "и": "иіїИІЇ", "і": "иіїИІЇ", "ф": "фѳФѲ"}


def _group(*sets: str) -> dict[str, str]:
    out = {}
    for s in sets:
        alts = s + s.upper()
        for ch in s:
            out[ch] = alts
    return out


# Polish diacritics on their base letters (the McCATMuS reader is NFD: its combining marks are dropped, so "ń" reads
# as "n"); y / i and i / j are written and read interchangeably in Galician spellings of Ukrainian names.
FOLD_PL = _group("aą", "cć", "eę", "lł", "nń", "oó", "sś", "zźż", "yij")


# ---------------------------------------------------------------- case forms

def _pl_forms(t: str) -> list[str]:
    """Polish case forms of a surname (the query is the masculine nominative or the family form). After k / g a
    following y or e is written i / ie (Kowalczuki, Kowalczukiem); the locative of -k / -g / -ch names is -u."""
    out = {t}
    if re.search(r"(ski|cki|dzki)$", t):
        st = t[:-1]
        out |= {st + s for s in ("i", "iego", "iemu", "im", "a", "iej", "ą", "ich", "imi")}
        out.add(t[:-2] + "cy")  # Kowalscy, Potoccy, Zawadzcy
        return sorted(out)
    if re.search(r"(ska|cka|dzka)$", t):
        return sorted(out | set(_pl_forms(t[:-1] + "i")))
    if t[-1] in "oa":  # Szewczenko, Kościuszko, Kobza: declined like feminine nouns in -a (and -owi / -em as men)
        st = t[:-1]
        kg = st[-1:] in ("k", "g")
        out |= {st + s for s in ("a", "ę", "ą", "owi", "ów", "owie", "om", "ach", "ami")}
        out |= {st + ("i" if kg else "y"), st + ("iem" if kg else "em")}
        # The dative / locative -ce / -dze (Kościuszko -> Kościuszce) is left out: metrical records hardly use it,
        # and the short changed stem brought many false finds in the tests.
        return sorted(out)
    if t[-1] in "eiuyąęó":
        return sorted(out)
    kg = t[-1] in "kg" or t.endswith("ch")
    stems = [t]
    m = re.fullmatch(r"(.*[aąeęioóuy].*?[^i])i?e([kc])", t)
    if m:  # the fleeting e: Kaczmarek -> Kaczmarka, Kowalec -> Kowalca, Krawiec -> Krawca (not Bek: no other vowel)
        stems.append(m[1] + m[2])
    for st in stems:
        out |= {st + s for s in ("a", "owi", "u", "owie", "ów", "om", "ami", "ach",
                                 "owa", "owej", "ową", "ówna", "ówny", "ównej", "ówną", "owna", "owny")}
        out.add(st + ("iem" if t[-1] in "kg" else "em"))
    if not kg and t[-1] in "bfmnpsw":  # Szuldys -> Szuldysie, Wołoszyn -> Wołoszynie
        out.add(t + "ie")
    return sorted(out)


# ---------------------------------------------------------------- the language table

@dataclass
class Lang:
    code: str
    title: str
    reader: str                                   # "crnn" or "kraken"
    fold: dict[str, str]
    letters: str                                  # regex class of the letters a surname may have
    forms: Callable[[str], list[str]] | None = None
    variants: Callable[[str], list[str]] = field(default=lambda t: [])
    kraken_model: Path | None = None
    verifier: Path | None = None
    weights: Path | None = None
    bind: bool = False                            # FamilySearch record binding (Russian films only)

    def nrm(self, w: str) -> str:
        """Lower case, letters of the language only (NFC)."""
        w = unicodedata.normalize("NFC", w).lower()
        w = re.sub(f"[^{self.letters}]", "", w)
        return w[:-1] if self.code == "ru" and w.endswith("ъ") else w


LANGS = {
    "ru": Lang("ru", "Russian church cursive", "crnn", FOLD_RU, "а-яёѣіїѳѵ", bind=True),
    "pl": Lang("pl", "Polish and Latin cursive", "kraken", FOLD_PL, "a-ząćęłńóśźżäöüéáíúůčšřž",
               forms=_pl_forms, kraken_model=config.KRAKEN_PL, verifier=config.VERIFIER_PL, weights=config.WEIGHTS_PL),
}
LANGS["ru"].verifier = config.E10
LANGS["ru"].weights = config.WEIGHTS

ACTIVE: Lang = LANGS["ru"]


def activate(code: str) -> Lang:
    """Make `code` the language of this process: letter folding of the keyword pass, word normalisation."""
    global ACTIVE
    if code not in LANGS:
        raise SystemExit(f"unknown language {code!r}: one of {', '.join(LANGS)}")
    ACTIVE = LANGS[code]
    return ACTIVE
