"""Getting scans for the search: files of Wikimedia Commons by their link, films of FamilySearch by their number.

Standard library only (the app imports it). Nothing here runs by itself: deephoard/app.py calls it for the
"download a book" page.

Wikimedia Commons: one connection, the program names itself in User-Agent, a "wait" answer (429 / 503 with
Retry-After) is obeyed. No ways around their limits.

FamilySearch: the person signs in themselves in a browser window that the program opens with its own profile; the
program never sees the password, it reads the session cookies of that window (Chrome DevTools protocol on a local
port) and then asks for the frames one by one with pauses. FamilySearch's terms do not allow automated downloading:
the page says so before the first download. Closed frames (401 / 403 while the session still works) are skipped. At a 429
the whole FamilySearch queue is silent for at least as long as the site asks and then goes on by itself (FsPace); after
several waits in a row without a single frame it stops, and the person says whether to go on. A film stops when it is
closed whole and when the session has expired: then the queue waits until the person signs in again.
"""
from __future__ import annotations

import http.client
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlencode, urljoin, urlparse

UA = "DeepHoard/1.0 (https://github.com/DenisGradov/DeepHoard)"
WIKI_HOSTS = (".wikimedia.org", ".wikisource.org", ".wikipedia.org")
FILE_NS = ("file", "файл", "image", "зображення", "index", "індекс", "индекс")
CAT_NS = ("category", "категорія", "категория")
DAS = (os.environ.get("DEEPHOARD_FS_DAS") or "https://sg30p0.familysearch.org/service/records/storage/dascloud/das/v2").rstrip("/")
FS_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
              "Accept": "application/json, text/plain, */*", "Referer": "https://www.familysearch.org/",
              "Accept-Language": "en-US,en;q=0.9"}
FS_PAUSE = (5.0, 9.0)       # seconds between two frames; longer after a refusal (FsPace)
FS_SLOW_MAX = 3.0           # the pause grows by half with each new refusal, up to this many times
FS_REST = 1800.0            # how long to be silent after a 429 that names no term
FS_REST_MIN = 600.0         # the shortest silence, also when the site names less
FS_REST_MAX = 6 * 3600.0    # the longest silence, unless the site itself asks for more
FS_KNOWN_MAX = 3600.0       # the longest silence a new refusal starts with
FS_WAITS = 5                # so many waits in a row may bring no frame, then the person says whether to go on
FS_FORGET = 24 * 3600.0     # a day without refusals: the usual pause and terms again


class Stop(Exception):
    """The person pressed stop."""


class Refused(Exception):
    """FamilySearch said no (the text is for the page)."""


class LoggedOut(Refused):
    """FamilySearch did not take the session: 401 / 403 or its sign-in page (a 403 may also be a closed film)."""


class TooMany(Refused):
    """FamilySearch asks to wait (429, or 503 with a term). wait: for how many seconds, None when it does not say."""

    def __init__(self, wait: float | None = None):
        super().__init__("FamilySearch просить зачекати: забагато запитів.")
        self.wait = wait


class NoLink(RuntimeError):
    """No connection to FamilySearch: nothing was answered."""


def nap(seconds: float, stopped) -> None:
    end = time.time() + seconds
    while time.time() < end:
        if stopped():
            raise Stop
        time.sleep(min(1.0, max(0.0, end - time.time())))


# ---------------------------------------------------------------- Wikimedia Commons

def wiki_title(url: str) -> tuple[str, str, str]:
    """A link of a file or category page -> (API host, "file" / "category", canonical title)."""
    u = urlparse(url.strip())
    host = u.netloc.lower()
    if host == "upload.wikimedia.org":
        return "commons.wikimedia.org", "file", "File:" + unquote(u.path.rsplit("/", 1)[-1])
    if u.scheme not in ("http", "https") or not host.endswith(WIKI_HOSTS):
        raise ValueError("Це не посилання на Вікісховище чи Вікіджерела. Скопіюйте адресу сторінки файлу книги.")
    if u.fragment.startswith("/media/"):
        title = unquote(u.fragment[7:])
    elif "/wiki/" in u.path:
        title = unquote(u.path.split("/wiki/", 1)[1])
    else:
        title = parse_qs(u.query).get("title", [""])[0]
    title = title.replace("_", " ").strip()
    ns, _, rest = title.partition(":")
    rest = rest.split("/")[0] if ns.lower() in ("index", "індекс", "индекс") else rest
    if rest and ns.lower() in FILE_NS:
        return host, "file", "File:" + rest
    if rest and ns.lower() in CAT_NS:
        return host, "category", "Category:" + rest
    raise ValueError("Потрібна адреса сторінки файлу книги (у ній є «File:» або «Файл:») чи категорії з файлами.")


def wiki_files(url: str) -> list[dict]:
    """The PDF and image files behind a link: [{"title", "url", "size", "pdf"}]."""
    host, kind, title = wiki_title(url)
    q = {"action": "query", "format": "json", "prop": "imageinfo", "iiprop": "url|size|mime"}
    if kind == "file":
        q["titles"] = title
    else:
        q.update(generator="categorymembers", gcmtitle=title, gcmtype="file", gcmlimit="200")
    req = urllib.request.Request(f"https://{host}/w/api.php?" + urlencode(q), headers={"User-Agent": UA})
    try:
        with _open(req, 60) as r:
            data = json.loads(r.read())
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise ValueError(f"Не вдалося запитати Вікісховище: {getattr(e, 'reason', e)}. Перевірте інтернет.") from e
    out = []
    for p in (data.get("query", {}).get("pages") or {}).values():
        ii = (p.get("imageinfo") or [{}])[0]
        mime, link = ii.get("mime", ""), ii.get("url", "")
        if mime in ("application/pdf", "image/jpeg", "image/png") and urlparse(link).netloc == "upload.wikimedia.org":
            out.append({"title": p["title"].split(":", 1)[-1], "url": link, "size": int(ii.get("size") or 0),
                        "pdf": mime == "application/pdf"})
    if not out:
        raise ValueError("За цим посиланням немає файлів PDF, jpg чи png. Відкрийте сторінку самого файлу книги і скопіюйте її адресу.")
    return sorted(out, key=lambda f: f["title"])


def wiki_search(text: str, limit: int = 30) -> list[dict]:
    """Files and categories of Wikimedia Commons whose name matches: [{"title", "kind": "file" / "category", "url"}]."""
    if not text.strip():
        raise ValueError("Впишіть, що шукати.")
    q = {"action": "query", "format": "json", "list": "search", "srsearch": text, "srnamespace": "6|14", "srlimit": str(limit)}
    req = urllib.request.Request("https://commons.wikimedia.org/w/api.php?" + urlencode(q), headers={"User-Agent": UA})
    try:
        with _open(req, 60) as r:
            data = json.loads(r.read())
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise ValueError(f"Не вдалося запитати Вікісховище: {getattr(e, 'reason', e)}. Перевірте інтернет.") from e
    out = []
    for h in data.get("query", {}).get("search") or []:
        t = h["title"]
        if h.get("ns") == 6 and not t.lower().endswith((".pdf", ".jpg", ".jpeg", ".png")):
            continue
        out.append({"title": t.split(":", 1)[-1], "kind": "category" if h.get("ns") == 14 else "file",
                    "url": "https://commons.wikimedia.org/wiki/" + quote(t.replace(" ", "_"), safe=":/()")})
    return out


def download(url: str, dest: Path, tick, stopped, headers: dict | None = None) -> None:
    """One file with resume (<dest>.part). tick(bytes done, bytes total); stopped() -> True to give up (Stop)."""
    tmp = dest.with_name(dest.name + ".part")
    for _ in range(8):
        done = tmp.stat().st_size if tmp.exists() else 0
        h = {"User-Agent": UA, **(headers or {}), **({"Range": f"bytes={done}-"} if done else {})}
        try:
            r = _open(urllib.request.Request(url, headers=h), 90)
        except urllib.error.HTTPError as e:
            if e.code in (429, 503):                      # asked to wait: wait as long as told
                wait = e.headers.get("Retry-After", "")
                nap(min(900, int(wait) if wait.isdigit() else 60), stopped)
                continue
            if e.code == 416 and done:                    # the part on disk is not a part of this file
                tmp.unlink()
                continue
            raise
        with r, tmp.open("ab" if done and r.status == 206 else "wb") as out:
            if r.status != 206:
                done = 0
            total = done + int(r.headers.get("Content-Length") or 0)
            try:
                while True:
                    chunk = r.read(1 << 18)
                    if not chunk:
                        break
                    out.write(chunk)
                    done += len(chunk)
                    tick(done, total)
                    if stopped():
                        raise Stop
            except (TimeoutError, ConnectionError, http.client.HTTPException):
                nap(5, stopped)                           # the connection broke: go on from the part on disk
                continue
        if total and done < total:
            continue                                      # the connection broke: go on from here
        os.replace(tmp, dest)
        return
    raise RuntimeError("з'єднання кілька разів обривалось або сервер просив зачекати; спробуйте пізніше")


# ---------------------------------------------------------------- FamilySearch

def fs_film_id(text: str) -> tuple[str, str]:
    """What the person pasted -> ("dgs", film number) or ("ark", image id)."""
    t = unquote(text.strip())
    m = re.fullmatch(r"(\d{6,9})", t) or re.search(r"/film/(\d{6,9})", t) or re.search(r"[?&](?:dgs|film|rmsId)=(\d{6,9})\b", t)
    if m:
        return "dgs", m.group(1).zfill(9)
    m = re.search(r"ark:/61903/(3:[12]:[\w-]+)", t)
    if m:
        return "ark", m.group(1)
    raise ValueError("Не бачу тут номера плівки. Вставте адресу сторінки з плівкою у FamilySearch або сам номер плівки (7-9 цифр).")


class _FsOnly(urllib.request.HTTPRedirectHandler):
    """The session cookie follows a redirect only inside FamilySearch (urllib would carry it to any host)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        u = urlparse(newurl)
        host = "." + (u.hostname or "")
        s3 = host.endswith(".amazonaws.com") and any(p == "s3" or p.startswith("s3-") for p in host.split("."))
        if u.scheme == "https" and s3 and urlparse(req.full_url).path.endswith("/dist.jpg"):
            # FamilySearch now answers dist.jpg with a pre-signed S3 link: follow it with a fresh request that carries
            # neither the session nor the old Host header (S3 refuses that with 403)
            return urllib.request.Request(newurl, headers={"User-Agent": FS_HEADERS["User-Agent"]}, method="GET")
        if u.scheme != "https" or not host.endswith(".familysearch.org"):
            raise urllib.error.HTTPError(newurl, code, "redirect outside FamilySearch", headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _fs():
    from . import config
    return urllib.request.build_opener(_FsOnly, urllib.request.HTTPSHandler(context=config.https_context()))


def _open(req, timeout):
    from . import config
    config.https_setup()
    return urllib.request.urlopen(req, timeout=timeout)


def retry_after(value: str | None) -> float | None:
    """The Retry-After header in seconds: it holds either a number of seconds or a date."""
    value = (value or "").strip()
    try:
        wait = float(value) if re.fullmatch("[0-9]{1,9}", value) else parsedate_to_datetime(value).timestamp() - time.time()
    except (TypeError, ValueError, OverflowError, OSError):
        return None
    return max(0.0, wait) if wait < 30 * 24 * 3600 else None    # more than a month: not seconds


def fs_answer(e: urllib.error.HTTPError, cookie: str = "") -> dict:
    """What FamilySearch answered, word for word, for the log: the code, the headers about its limits (of the rest only
    the names), the start of the text. The session itself, e-mails, addresses of computers and
    long strings with digits, which may be keys, are cut out."""
    own = sorted({v for v in re.split(r"[;=\s]+", cookie) if len(v) > 7}, key=len, reverse=True)

    def hide(s: str) -> str:
        for v in own:
            s = s.replace(v, "...")
        return re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+|(?=[\w-]*\d)[\w-]{24,}"
                      r"|\d{1,3}(?:\.\d{1,3}){3}|(?:[\da-fA-F]{0,4}:){3,}[\da-fA-F.]*", "...", " ".join(s.split()))
    try:
        text = e.read(4000).decode("utf-8", "replace") if e.fp else ""
    except (OSError, ValueError, http.client.HTTPException):
        text = ""
    heads = {k: hide(v)[:200] for k, v in (e.headers or {}).items()
             if re.search(r"retry|limit|remain|reset|quota|warning|processing|^(server|date|content-type)$", k, re.I)}
    return {"code": e.code, "reason": hide(str(e.reason)), "headers": heads, "text": hide(text)[:600],
            "other_headers": sorted({k.lower() for k in (e.headers or {})} - {k.lower() for k in heads})}


def fs_error(e: urllib.error.HTTPError, url: str) -> Exception:
    """The refusal of FamilySearch in the words of the page."""
    if e.code in (401, 403):
        return LoggedOut("FamilySearch не пускає: вхід застарів або ця плівка відкрита не всім. Увійдіть ще раз; якщо не допоможе, "
                         "плівку можна дивитися лише в читальні FamilySearch.")
    if e.code == 429 or (e.code == 503 and e.headers and e.headers.get("Retry-After")):      # 503: out of service, with a term
        return TooMany(retry_after(e.headers.get("Retry-After") if e.headers else None))
    if e.code == 404:
        return ValueError("FamilySearch не знає такої плівки. Перевірте номер.")
    if 300 <= e.code < 400:
        # where the refused redirect led: the scheme and the host only, the rest of a signed link stays out of the log
        to = (e.headers.get("Location") if e.headers else "") or ""
        u = urlparse(urljoin(url, to))
        if to and u.hostname:
            return RuntimeError(f"FamilySearch відповів помилкою {e.code}: переспрямування на {u.scheme}://{u.hostname}")
    return RuntimeError(f"FamilySearch відповів помилкою {e.code}")


ASKED = [0]                 # requests to FamilySearch since the last 429, for the log


def fs_get(url: str, cookie: str, timeout: int = 90) -> bytes:
    ASKED[0] += 1
    try:
        with _fs().open(urllib.request.Request(url, headers={**FS_HEADERS, "Cookie": cookie}), timeout=timeout) as r:
            if "text/html" in (r.headers.get("Content-Type") or "") and not url.endswith(".jpg"):
                raise LoggedOut("FamilySearch просить увійти знову. Натисніть «Увійти у FamilySearch».")
            return r.read()
    except urllib.error.HTTPError as e:
        err = fs_error(e, url)
        err.answer = fs_answer(e, cookie)
        raise err from e
    except (urllib.error.URLError, OSError, http.client.HTTPException) as e:
        raise NoLink(f"немає зв'язку з FamilySearch: {getattr(e, 'reason', e)}") from e


def fs_session_ok(cookie: str) -> bool:
    try:
        json.loads(fs_get(f"{DAS}/dgs:007812391", cookie, 30))
        return True
    except TooMany:                                       # says nothing about the session
        raise
    except (Refused, ValueError):
        return False


def fs_probe(cookie: str, apid: str = "") -> None:
    """Passes when FamilySearch still serves this session, else raises its answer (LoggedOut, 429, ...). apid: a frame
    of the film in hand that has already come - its picture is asked for again, so a site that has stopped giving
    pictures (while it still answers about films) is not taken for a run of closed frames. Without it: an open film."""
    if apid:
        fs_picture(apid, cookie)
    else:
        fs_get(f"{DAS}/dgs:007812391", cookie, 30)


def fs_session_gone(cookie: str) -> bool:
    """FamilySearch itself refuses this session on an open film (not a closed film, not a broken connection)."""
    try:
        fs_probe(cookie)
        return False
    except LoggedOut:
        return True
    except TooMany:
        raise
    except (Refused, ValueError, RuntimeError):
        return False


def fs_film(kind: str, ident: str, cookie: str) -> dict:
    """{"film": number or id, "frames": [image id, ...]} in the order of the film."""
    node = json.loads(fs_get(f"{DAS}/{'dgs:' + ident if kind == 'dgs' else ident}", cookie))
    if kind == "ark":                                     # an image: its film is the parent node
        parent = node.get("parentApid") or node.get("parent") or ((node.get("parents") or [{}])[0] or {}).get("apid")
        if isinstance(parent, dict):
            parent = parent.get("apid")
        if not parent:
            raise ValueError("За цим посиланням не вдалося визначити плівку. Вставте номер плівки (7-9 цифр): він є на сторінці каталогу біля значка фотоапарата.")
        node = json.loads(fs_get(f"{DAS}/{parent}", cookie))
    apid = node["apid"]
    kids = json.loads(fs_get(f"{DAS}/{apid}/children", cookie, 180)).get("children", [])
    kids.sort(key=lambda c: c.get("order", 0))
    if not kids:
        raise ValueError("У цій плівці немає знімків.")
    name = ident if kind == "dgs" else re.sub(r"\D", "", str(node.get("dgsNum") or node.get("name") or "")) or re.sub(r"[^\w-]", "_", apid)[-12:]
    return {"film": name, "frames": [c["apid"] for c in kids]}


def fs_picture(apid: str, cookie: str) -> bytes:
    data = fs_get(f"{DAS}/{apid}/dist.jpg", cookie, 180)
    if data[:2] != b"\xff\xd8":
        raise LoggedOut("FamilySearch віддав не знімок, а сторінку входу. Увійдіть ще раз.")
    return data


def fs_frame(apid: str, cookie: str, dest: Path) -> None:
    data = fs_picture(apid, cookie)
    tmp = dest.with_suffix(".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, dest)


def fs_pause(stopped, slow: float = 1.0) -> None:
    nap(random.uniform(*FS_PAUSE) * slow, stopped)


class FsPace:
    """How often FamilySearch is asked and how long it is left alone after a 429. One for the whole queue, not for a film.
    Kept on the disk, so that a restart does not forget the wait.

    After a refusal there is silence for at least as long as the site asks. When it refuses again right after that, the
    silence goes on for as long again as it has lasted, and the whole silence that helped is the first one of the next
    refusal. After FS_WAITS such waits the queue stops (vain). Each new refusal (not a repeated one right after the
    silence) also makes the pause between two frames longer. A day without refusals: all from the start."""

    KEEP = ("until", "first", "tries", "known", "slow", "last")

    def __init__(self, file: Path):
        self.file, self.lock = file, threading.Lock()
        self.got, self.began = 0, 0.0                     # answers since the last silence and when they began, for the log
        self.reset()
        try:
            d = json.loads(file.read_text(encoding="utf-8"))
            for k in self.KEEP:
                setattr(self, k, max(0.0, float(d[k])))
            self.slow = min(max(1.0, self.slow), FS_SLOW_MAX)
        except (OSError, ValueError, KeyError, TypeError):
            self.reset()

    def reset(self) -> None:
        self.until = self.first = self.tries = self.known = self.last = 0.0
        self.slow = 1.0

    def save(self) -> None:
        try:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            self.file.write_text(json.dumps({k: getattr(self, k) for k in self.KEEP}), encoding="utf-8")
        except OSError:
            pass                                          # the wait still holds until the program is closed

    def left(self) -> float:
        """Seconds of silence still to go; 0 = ask away."""
        now = time.time()
        if now < self.last - 60:                          # the clock of the computer was set back
            self.until = min(self.until, now + FS_REST)
        return max(0.0, self.until - now)

    def vain(self) -> bool:
        """So many waits in a row have brought no frame: the queue stops, the person says whether to go on."""
        return self.tries > FS_WAITS

    def again(self) -> None:
        """The person says to go on: the waits are counted from the start."""
        with self.lock:
            if self.vain():
                self.first = self.tries = 0
                self.save()

    def came(self) -> None:
        """The site answers again: a frame has come or is closed."""
        with self.lock:
            if self.first:
                if self.tries > 1:                        # the first term was too short: start with the one that helped
                    self.known = min(self.until - self.first, FS_KNOWN_MAX)
                self.first = self.tries = self.got = 0
                self.save()
            if not self.got:
                self.began = time.time()
            self.got += 1

    def refused(self, wait: float | None) -> None:
        """A 429 has come; wait: the seconds the site asks for."""
        with self.lock:
            now, asked = time.time(), FS_REST if wait is None else max(FS_REST_MIN, wait)
            if self.last and now - self.last > FS_FORGET:
                self.reset()
            if now - self.until > FS_REST_MIN:            # nobody asked for a while: not a refusal right after the wait
                self.first = self.tries = 0
            if not self.first:
                self.first, rest = now, max(asked, self.known)
                self.slow = min(self.slow * 1.5, FS_SLOW_MAX)
            else:
                rest = max(asked, now - self.first)
            self.tries += 1
            if self.vain():                               # the person says when to go on: not later than the site lets
                rest = asked
            self.until = now + max(self.left(), max(asked, min(rest, FS_REST_MAX)) * 1.03 + 5)    # never sooner than it was
            self.last, self.got = now, 0
            self.save()

    def pause(self, stopped) -> None:
        """Between two frames."""
        if self.slow > 1 and time.time() - self.last > FS_FORGET:
            with self.lock:
                self.reset()
                self.save()
        fs_pause(stopped, self.slow)
