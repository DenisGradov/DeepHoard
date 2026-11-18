"""Which surnames the whole-library scan looks for on which film.

Surnames: config.QUERIES (DEEPHOARD_QUERIES, default scan_queries.txt; one per line, # comments).
Scope:    config.SCOPE (DEEPHOARD_SCOPE, default scan_scope.json)  {surname: [pieces of the film title] | ["*"]};
          a surname that is not listed, and a film without a title, match everything.
Film titles: <library>/films.json (list of {"dgs": film number, "title": ...}), or pass the title yourself.

    python -m deephoard.scope                  # table: film -> surnames
    python -m deephoard.scope 004001234        # the surnames of one film, one per line (feed to --queries)
"""
from __future__ import annotations

import json
import sys

from . import config

QUERIES = config.QUERIES
SCOPE = config.SCOPE
FILMS = config.LIBRARY / "films.json"


def queries() -> list[str]:
    try:
        return [x.strip() for x in QUERIES.read_text(encoding="utf-8-sig").splitlines() if x.strip() and not x.startswith("#")]
    except OSError:
        return []


def scope() -> dict[str, list[str]]:
    try:
        d = json.loads(SCOPE.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return {k.lower(): [str(p).lower() for p in v] for k, v in d.items() if not k.startswith("_") and isinstance(v, list)}


def allowed(surname: str, title: str | None, sc: dict[str, list[str]] | None = None) -> bool:
    sc = scope() if sc is None else sc
    pieces = sc.get(surname.lower())
    if not pieces or "*" in pieces or not title:
        return True
    t = title.lower()
    return any(p in t for p in pieces)


def titles() -> dict[str, str]:
    try:
        return {str(f["dgs"]): f.get("title") or "" for f in json.loads(FILMS.read_text(encoding="utf-8"))}
    except (OSError, ValueError, KeyError):
        return {}


def for_film(dgs: str, title: str | None = None) -> list[str]:
    title = titles().get(dgs) if title is None else title
    sc = scope()
    return [q for q in queries() if allowed(q, title, sc)]


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ("-h", "--help"):
        print(__doc__)
        return
    if argv:
        print("\n".join(for_film(argv[0])))
    else:
        sc, qs = scope(), queries()
        for dgs, t in sorted(titles().items()):
            print(dgs, "|", t[:60], "|", ", ".join(q for q in qs if allowed(q, t, sc)))


if __name__ == "__main__":
    main()
