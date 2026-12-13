#!/usr/bin/env python3
"""Human Text Generator. Check a UTF-8 batch of UI strings locally with the Python standard library."""
import argparse
import collections
import json
import re
import sys
import unicodedata as ud
from pathlib import Path

SHORT = {"button", "title", "label", "counter"}
KINDS = SHORT | {"instruction", "question", "message", "feedback", "hint", "dialogue", "fragment"}
VAR = re.compile(r"\{\{\s*[\w.]+\s*\}\}|\{[\w.]+\}")
WORD = re.compile(r"[А-ЯІЇЄҐа-яіїєґ’]+")
PL = set("ви вас вам вами ваш ваша ваше ваші вашого вашої вашому вашій вашим вашими ваших вашу вашім".split())
SG = set("ти тебе тобі тобою твій твоя твоє твої твого твоєї твоєму твоїй твоїм твоїми твоїх твою твому".split())
# Deliberately finite. A suffix alone could misclassify nouns or third-person verbs.
VERBS = """
вибери виберіть
обери оберіть
перевір перевірте
впиши впишіть
напиши напишіть
назви назвіть
запиши запишіть
перепиши перепишіть
послухай послухайте
слухай слухайте
прослухай прослухайте
прочитай прочитайте
читай читайте
натисни натисніть
торкнися торкніться
торкнись торкніться
торкайся торкайтеся
поглянь погляньте
подивись подивіться
подивися подивіться
познач позначте
розстав розставте
заповни заповніть
скажи скажіть
підкажи підкажіть
знайди знайдіть
розкажи розкажіть
перекажи перекажіть
повтори повторіть
повторюй повторюйте
спробуй спробуйте
почни почніть
увімкни увімкніть
вимкни вимкніть
продовж продовжте
заверши завершіть
відкрий відкрийте
закрий закрийте
з’єднай з’єднайте
постав поставте
згадай згадайте
дай дайте
відповідай відповідайте
повернися поверніться
повернись поверніться
зверни зверніть
додай додайте
збережи збережіть
введи введіть
вибирай вибирайте
відзнач відзначте
виконай виконайте
зроби зробіть
перейди перейдіть
переклади перекладіть
порівняй порівняйте
запам’ятай запам’ятайте
допоможи допоможіть
вибач вибачте
знаєш знаєте
хочеш хочете
можеш можете
зможеш зможете
бачиш бачите
чуєш чуєте
маєш маєте
пам’ятаєш пам’ятаєте
думаєш думаєте
спробуєш спробуєте
вважаєш вважаєте
працюєш працюєте
повториш повторите
зробиш зробите
обирай обирайте
відкривай відкривайте
зачекай зачекайте
збери зберіть
перемкни перемкніть
підбери підберіть
вкажи вкажіть
запитай запитайте
пропусти пропустіть
розставляй розставляйте
заповнюй заповнюйте
прибери приберіть
вибачай вибачайте
послухаєш послухаєте
звернися зверніться
облиш облиште
перевіряй перевіряйте
підтвердь підтвердьте
тримай тримайте
пиши пишіть
говори говоріть
роби робіть
відміть відмітьте
надішли надішліть
підтверди підтвердіть
доповни доповніть
відтвори відтворіть
подумай подумайте
використай використайте
звернись зверніться
переходь переходьте
зміни змініть
відклади відкладіть
порівнюй порівнюйте
увійди увійдіть
вийди вийдіть
поверни поверніть
завантаж завантажте
скасуй скасуйте
видали видаліть
віднови відновіть
онови оновіть
відправ відправте
відредагуй відредагуйте
скопіюй скопіюйте
переглянь перегляньте
здійсни здійсніть
збережеш збережете
надішлеш надішлете
відкриєш відкриєте
повернешся повернетеся
"""
VERB_S, VERB_P = [set(items) for items in zip(*(line.split() for line in VERBS.splitlines() if line))]

DASH_EXTRA = set("\u00ad\u2043\u2212\ufe58\ufe63\uff0d\u2e3a\u2e3b")
UA = "А-Яа-яІіЇїЄєҐґ"

# These forms also name objects in common UI phrases. Only exempt noun contexts.
NOUN_CONTEXT = {
    "зміни": (r"зберегти|збережіть|зберігати|скасувати|скасуйте|внести|внесіть|"
              r"переглянути|перегляньте|підтвердити|підтвердьте|незбережені|усі|всі|останні|ці|ваші",
              r"(?:не\s+)?(?:збережено|внесено|скасовано|застосовано)|набудуть|набули|внесені|збережені"),
    "назви": (r"перевірте|перевірити|змінити|змініть|введіть|ввести|вкажіть|нові|усі|всі|ці",
              r"файлів|папок|книжок|розділів|сторінок"),
    "переклади": (r"показати|покажіть|перевірити|перевірте|нові|усі|всі|ваші", r"слів|фраз|збережено"),
}


def noun_context(text, match):
    word = match.group().lower()
    if word not in NOUN_CONTEXT:
        return False
    before, after = NOUN_CONTEXT[word]
    left = text[:match.start()].lower()
    right = text[match.end():].lower()
    return bool(re.search(rf"\b(?:{before})\s+$", left)
                or re.match(rf"\s+(?:{after})\b", right))


# Offer a second reading of these phrases. Keep facts and the reader's register.
WORDING = {
    "uk": (
        (r"на даний момент", "Consider зараз or omit the time if already clear"),
        (r"здійсн(?:ити|іть|и|ювати) перевірку", "Consider a form of перевірити"),
        (r"з метою здійснення", "Name the action and why it matters"),
    ),
    "en": (
        (r"at this point in time", "Consider now or omit the time if already clear"),
        (r"in order to be able to", "Check whether 'to' keeps the same meaning"),
    ),
}


PROFILE_KEYS = {"language", "address", "terms", "voice"}
FIELDS = {"id", "kind", "text", "source", "action", "lang", "scene", "address", "quotes"}


def profile_for(config):
    if not isinstance(config, dict) or set(config) - PROFILE_KEYS:
        raise ValueError("Invalid profile or unsupported profile setting")
    profile = {"language": "uk", "address": "ти", "terms": {}, "voice": ""}
    profile.update(config)
    if profile["language"] not in ("uk", "en") or profile["address"] not in ("ти", "ви"):
        raise ValueError("Profile expects language uk/en and Ukrainian address ти/ви")
    if not isinstance(profile["voice"], str):
        raise ValueError("voice must be a string")
    terms = profile["terms"]
    if not isinstance(terms, dict) or not all(
        isinstance(v, str) and WORD.fullmatch(k) and WORD.fullmatch(v)
        and k == k.lower() and v == v.lower() and k != v for k, v in terms.items()
    ) or set(terms).intersection(terms.values()):
        raise ValueError("terms must map lowercase Ukrainian words to preferred forms")
    return profile


def validate(rows, profile):
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a non-empty JSON array")
    ids = set()
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict) or set(row) - FIELDS:
            raise ValueError(f"Row {i}: invalid object or unsupported field")
        if any(not isinstance(v, str) for k, v in row.items() if k != "quotes"):
            raise ValueError(f"Row {i}: expected string fields")
        key = row.get("id", "")
        if not key.strip() or key in ids or row.get("kind") not in KINDS or "text" not in row:
            raise ValueError(f"Row {i}: check unique id, kind and text")
        ids.add(key)
        lang = row.get("lang", profile["language"])
        if lang not in ("uk", "en"):
            raise ValueError(f"{key}: lang must be uk or en")
        if row["kind"] == "dialogue" and lang == "uk":
            if not row.get("scene", "").strip() or row.get("address") not in ("ти", "ви"):
                raise ValueError(f"{key}: Ukrainian dialogue needs scene and address")
        elif "address" in row:
            raise ValueError(f"{key}: set address in the project profile, not a UI row")
        quotes = row.get("quotes", [])
        if not isinstance(quotes, list) or not all(isinstance(q, str) and q.strip() for q in quotes):
            raise ValueError(f"{key}: quotes must be a list of non-empty strings")
        rest = row["text"]
        for q in sorted(quotes, key=len, reverse=True):
            if q.strip() == row["text"].strip() or q not in rest:
                raise ValueError(f"{key}: quote must match a distinct part of the text")
            rest = rest.replace(q, "\0", 1)


def check(rows, config=None):
    profile = profile_for({} if config is None else config)
    validate(rows, profile)
    issues, actions, scenes = [], {}, {}
    for row in rows:
        key, kind, t = row["id"], row["kind"], row["text"]
        lang = row.get("lang", profile["language"])
        uk = lang == "uk"
        dialog = kind == "dialogue"

        def flag(code, detail):
            issues.append((key, code, detail))

        if not t.strip():
            flag("empty", "Empty text")
            continue
        if "source" in row and collections.Counter(VAR.findall(t)) != collections.Counter(VAR.findall(row["source"])):
            flag("variables", "Placeholder spelling or count changed")
        if re.search(r"[{}]", VAR.sub("", t)):
            flag("braces", "Unexpected brace or unsupported placeholder syntax")
        for c in sorted(set(t)):
            if c != "-" and (ud.category(c) == "Pd" or c in DASH_EXTRA):
                flag("dash", f"Use U+002D instead of U+{ord(c):04X}")
        if "--" in t or re.search(r"(?<=\S)- | -(?=\S)", t):
            flag("hyphen", "Check hyphen spacing")
        if t != t.strip() or re.search(r" {2,}|[\t\n\r\u200b\ufeff]| +[,.!?:;…]|« | »", t):
            flag("spacing", "Check spaces or hidden characters")
        if t.count("«") != t.count("»") or re.search(r"^[^«]*»|«[^»]*«", t):
            flag("quotes", "Unbalanced quotes")
        if uk and ('"' in t or t.count("“") != t.count("”") or (("“" in t or "”" in t) and "«" not in t)):
            flag("quote-style", "Use Ukrainian quotes")
        if re.search("[" + UA + "][" + chr(39) + "ʼ‘`][" + UA + "]", t):
            flag("apostrophe", "Use ’ inside Ukrainian words")

        free = t
        for q in sorted(row.get("quotes", []), key=len, reverse=True):
            free = free.replace(q, "\0", 1)
        free = VAR.sub("X", free.replace("\0", "X"))
        # A period inside a filename or email is normal. For English lowercase
        # restarts, look for a common next instruction followed by another word.
        if re.search(r"[,;:!?](?=[^\W\d_])|[.](?=[" + UA + r"A-Z])", free) or re.search(
            r"[a-z]\.(?:try|check|please|click|open|select|enter|go|wait|you|we)\s+[a-z]", free
        ):
            flag("separator", "Missing space after punctuation")
        if kind != "fragment":
            start = re.sub(r'^[«“(\s-]*', '', t)
            if start and start[0].islower():
                flag("case", "Start with an uppercase letter")
            if kind in SHORT and re.search(r"[.!?,:;…]$", t):
                flag("ending", "Remove terminal punctuation")
            if kind == "question" and not t.endswith("?"):
                flag("ending", "End the question with ?")
            if kind not in SHORT | {"question"} and not re.search(r"[.?!][»”]?$", t):
                flag("ending", "Missing sentence ending")
            if re.search(r"[.?!…]{2,}|[?!]»\.$|[,:;][.?!,:;]|[.?!][,;:]", t):
                flag("punctuation", "Repeated punctuation")
            sentences = re.sub(r"\b(\d+)\s+(хв|год|сек)\.(?=\s+[а-яіїєґ])", r"\1 \2", free)
            if re.search(r"[.!?][»”]?\s+(?:-\s+)?[«“(]?[a-zа-яіїєґ]", sentences):
                flag("case", "Lowercase after a sentence break")
            if not dialog:
                for phrase, detail in WORDING[lang]:
                    if re.search(rf"\b{phrase}\b", free, re.I):
                        flag("wording-review", detail)
                if uk and re.search(r"\b(?:[Мм]ожеш|[Мм]ожете|[Хх]очеш|[Хх]очете)\s+"
                                    r"[А-ЯІЇЄҐ][а-яіїєґ’]+ти(?:ся)?\b", free):
                    flag("case", "Check capitalization of the infinitive")
            if not dialog and re.search(r"[!…]|\.{2,}|[\U0001F300-\U0001FAFF]", free):
                flag("tone", "Check expressive punctuation or emoji")
            if not dialog and re.search(r"\b[А-ЯІЇЄҐ]{3,}\b", free):
                flag("caps", "Check all caps")
        if re.search(r"[A-Za-z][’ʼ‘][A-Za-z]", free):
            flag("english-apostrophe", "Use the straight English apostrophe")
        if uk and kind in SHORT | {"question"}:
            caption = re.sub("«[^»]+»", "X", free)
            for m in re.finditer(r"(?<= )[А-ЯІЇЄҐ][а-яіїєґ’]+", caption):
                if not caption[:m.start()].rstrip().endswith((".", "!", "?")):
                    flag("title-case", f"Check capitalization of {m.group()}")
        if uk and kind != "fragment":
            addr = row["address"] if dialog else profile["address"]
            if dialog:
                if scenes.setdefault(row["scene"], addr) != addr:
                    flag("scene", "Address changed for the same pair of speakers")
            if not dialog and addr == "ти":
                for v in re.findall(r"\b[а-яіїєґ]+(?:уєте|аєте|ієте|етеся|йтеся|йте|іться)\b", free.lower()):
                    if v not in VERB_P:
                        flag("verb-review", f"Check who {v} addresses")
            for m in WORD.finditer(free):
                word = m.group()
                low = word.lower()
                if low in ((PL | VERB_P) if addr == "ти" else (SG | VERB_S)) and not noun_context(free, m):
                    flag("address", f"Check {word}, expected {addr}")
                if low in PL | SG and word != low:
                    prefix = free[:m.start()].rstrip(" «“(-")
                    if word != low.capitalize() or (prefix and prefix[-1] not in ".?!"):
                        flag("pronoun-case", f"Check pronoun case: {word}")
                if not dialog and low in profile["terms"]:
                    flag("term", "Prefer " + profile["terms"][low])
        if row.get("action"):
            group = (lang, kind, row["action"])
            prev, old = actions.setdefault(group, (key, t))
            if old != t:
                flag("consistency", f"Same action has different wording in {prev}")
    return issues


def unique_object(items):
    result = {}
    for k, v in items:
        if k in result:
            raise ValueError(f"Duplicate JSON field: {k}")
        result[k] = v
    return result


def read_json(path):
    raw = sys.stdin.read() if path is None else path.read_text(encoding="utf-8")
    return json.loads(raw, object_pairs_hook=unique_object)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", nargs="?", type=Path, help="JSON file, default stdin")
    parser.add_argument("--profile", type=Path, help="Project settings. Defaults to .human-text-generator.json in the current folder")
    args = parser.parse_args()
    default = Path(".human-text-generator.json")
    config = read_json(args.profile or default) if args.profile or default.exists() else {}
    profile = profile_for(config)
    rows = read_json(args.batch)
    errors = check(rows, profile)
    for key, code, detail in errors:
        print(f"{key} [{code}] {detail}")
    print(f"Strings: {len(rows)}. Findings: {len(errors)}.")
    return int(bool(errors))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError) as exc:
        print(f"Input error: {exc}", file=sys.stderr)
        sys.exit(2)
