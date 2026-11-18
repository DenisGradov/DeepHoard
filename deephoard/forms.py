"""Extended surname forms (both genders, more cases, bare stem, Ukrainian feminine -чка/-ова on a masculine base).

Input = the index token as textnorm.nrm normalises it (lower case, modern letters, no final ъ). Pre-reform folding
(е/ѣ, и/і, ф/ѳ, optional final ъ) stays in the keyword builder.

Used in two places:
  * page-wide with --new-forms (lite set; measured: more finds on one test film, but -10 points at 2 % false alarms
    on another, so off by default);
  * inside the band of an index record that carries the surname (v4, bind_post.alt_forms), where it helps.
"""
from __future__ import annotations

import json

from . import config
from .textnorm import forms as old_forms

VOW = set("аеиоуыэюя")
CONS_CASES = ("", "а", "у", "ом", "ым", "е", "ы", "ой", "ою", "ых", "ым", "ов")   # masc noun-like + -ым(ъ) instr.
FEM_A = ("а", "ы", "у", "ой", "ою", "е", "и")
ADJ_M = ("ий", "ый", "ой", "ого", "аго", "ому", "ым", "им", "ом", "ем", "ия", "ию", "ии", "ием", "ей")
ADJ_F = ("ая", "ой", "ою", "ую", "ей", "ея", "ые")


def bases(t: str) -> set[tuple[str, str]]:
    """(kind, stem) pairs. kind: 'c' consonant-final masculine noun (stem = full word), 'adj' adjectival
    (stem without ending), 'fa' feminine in -а (stem without а), 'o' undeclined -о (stem without о), 'raw'."""
    out = {("raw", t)}
    if len(t) < 3:
        return out
    # adjectival
    for e in ("ская", "цкая", "ская"):
        if t.endswith(e):
            out.add(("adj", t[:-2]))
    for e in ("ий", "ый", "ой", "ая", "яя", "ия"):
        if t.endswith(e) and len(t) > 4:
            out.add(("adj", t[:-2]))
    if t.endswith("ий") or t.endswith("ия"):
        out.add(("adj", t[:-2]))
    # feminine -ова/-ева/-ина/-ына -> masc -ов/-ев/-ин; and the bare stem (Малышова -> Малыш, Медведенкова -> Медведенко)
    for e in ("ова", "ева", "ёва", "ина", "ына"):
        if t.endswith(e):
            out.add(("c", t[:-1]))
            st = t[:-3]
            if len(st) >= 3:
                if st.endswith("енк") or st.endswith("нк") or st.endswith("чк"):
                    out.add(("o", st))
                else:
                    out.add(("c", st))
                if st.endswith("и") and len(st) >= 4:          # Пензиева -> Пензий
                    out.add(("adj", st[:-1]))
                if st.endswith("ь") or st.endswith("й"):
                    out.add(("c", st))
    # Ukrainian feminine -чка/-ячка (Хижнячка -> Хижняк)
    if t.endswith("ячка"):
        out.add(("c", t[:-4] + "як"))
    elif t.endswith("ичка"):
        out.add(("c", t[:-4] + "ик"))
    # feminine in -а of a consonant name (Солодовника, Цокала, Чуба, Малыша)
    if t.endswith("а") and not t.endswith(("ая", "ова", "ева", "ина", "ына")):
        out.add(("c", t[:-1]))
        out.add(("fa", t[:-1]))
    if t.endswith("ия") or t.endswith("ья"):
        out.add(("adj", t[:-2]))
    # masculine consonant-final -> feminine
    if t[-1] not in VOW and t[-1] not in "йь":
        out.add(("c", t))
        if t.endswith(("ов", "ев", "ин", "ын")):
            out.add(("fa", t))
    if t.endswith("ь"):
        out.add(("c", t))
    if t.endswith("о"):
        out.add(("o", t[:-1]))
    if t.endswith("й") and not t.endswith(("ий", "ый", "ой")):
        out.add(("c", t))
    return out


def expand(kind: str, st: str) -> set[str]:
    if kind == "raw":
        return {st}
    if kind == "c":
        if st.endswith("ь"):
            b = st[:-1]
            return {st, b + "я", b + "ю", b + "ем", b + "и", b + "ей"}
        if st.endswith("й"):
            b = st[:-1]
            return {st, b + "я", b + "ю", b + "ем"}
        return {st + e for e in CONS_CASES}
    if kind == "fa":
        return {st + e for e in FEM_A}
    if kind == "adj":
        return {st + e for e in ADJ_M + ADJ_F}
    if kind == "o":
        return {st + "о", st + "а", st + "у", st + "ы", st + "ой", st + "ою", st + "ом"}
    return set()


def new_forms(t: str) -> list[str]:
    out = set(old_forms(t))
    for k, st in bases(t):
        out |= expand(k, st)
    return sorted(f for f in out if len(f) >= 3)


_GN = None


def given_name_forms() -> set[str]:
    """Case forms of common given names (optional JSON list, config.GIVEN_NAMES; empty if the file is missing)."""
    global _GN
    if _GN is None:
        p = config.GIVEN_NAMES
        names = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
        _GN = set()
        for n in names:
            _GN |= set(old_forms(n))
            _GN |= {n + e for e in ("а", "у", "ом", "е", "ы", "я", "ю", "ем", "ой", "ою", "и")}
            if n.endswith(("ий", "ия")):
                _GN |= {n[:-2] + e for e in ("ий", "ия", "ию", "ии", "ием", "ей")}
    return _GN


def new_forms_lite(t: str) -> list[str]:
    """new_forms without the two sources of false alarms seen on a test film: the bare stem of a -ова/-ева/-ина/-ына
    name (unless -енко/-нко/-чко) and any added form that is a case form of a common given name (Антонова -> Антон)."""
    old = set(old_forms(t))
    out = set(old)
    for k, st in bases(t):
        if k == "c" and any(t == st + e for e in ("ова", "ева", "ёва", "ина", "ына")):
            continue  # bare stem
        out |= expand(k, st)
    gn = given_name_forms()
    return sorted(f for f in out if len(f) >= 3 and (f in old or f not in gn))


def fem_to_masc(t: str) -> list[str]:
    """Only the feminine index entry -> masculine conversion (a bride or mother indexed in the feminine, written in
    the masculine on the page): -ова/-ева/-ёва/-ина/-ына -> nominative -ов/-ев/-ин/-ын (its genitive is the feminine
    form itself, already searched); -ская/-цкая -> -скій/-скаго/-ского (й/і folding as in the keyword pass).
    Nothing else; [] for any other ending."""
    for e in ("енкова", "нкова", "чкова"):  # Васильченкова -> Васильченко (gen. -енка)
        if t.endswith(e):
            st = t[:-3]
            return [st + "о", st + "а"]
    for e in ("ова", "ева", "ёва", "ина", "ына"):
        if t.endswith(e) and len(t) > len(e) + 1:
            return [t[:-1]]
    for e in ("ская", "цкая"):
        if t.endswith(e):
            st = t[:-2]
            return [st + "ий", st + "аго", st + "ого"]
    return []
