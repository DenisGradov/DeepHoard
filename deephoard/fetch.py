"""Getting scans for the search: files of Wikimedia Commons by their link, films of FamilySearch by their number.

Standard library only (the app imports it). Nothing here runs by itself: deephoard/app.py calls it for the
"download a book" page.

Wikimedia Commons: one connection, the program names itself in User-Agent, a "wait" answer (429 / 503 with
Retry-After) is obeyed. No ways around their limits.

FamilySearch: the person signs in themselves in a browser window that the program opens with its own profile; the
program never sees the password, it reads the session cookies of that window (Chrome DevTools protocol on a local
port) and then asks for the frames one by one with pauses. FamilySearch's terms do not allow automated downloading:
the page says so before the first download. Closed frames (401 / 403 while the session still works) are skipped; the
download stops at a 429, when the session has expired and when the film is closed whole.
"""
from __future__ import annotations

import http.client
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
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
FS_PAUSE = (1.5, 3.0)       # seconds between two frames


class Stop(Exception):
    """The person pressed stop."""


class Refused(Exception):
    """FamilySearch said no (the text is for the page)."""


class LoggedOut(Refused):
    """FamilySearch did not take the session: 401 / 403 or its sign-in page (a 403 may also be a closed film)."""


class RateLimited(Refused):
    """FamilySearch answered 429; retry_after is the wait in seconds."""
    def __init__(self, message: str, retry_after: int = 600):
        super().__init__(message)
        self.retry_after = retry_after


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


def fs_get(url: str, cookie: str, timeout: int = 90) -> bytes:
    try:
        with _fs().open(urllib.request.Request(url, headers={**FS_HEADERS, "Cookie": cookie}), timeout=timeout) as r:
            if "text/html" in (r.headers.get("Content-Type") or "") and not url.endswith(".jpg"):
                raise LoggedOut("FamilySearch просить увійти знову. Натисніть «Увійти у FamilySearch».")
            return r.read()
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise LoggedOut("FamilySearch не пускає: вхід застарів або ця плівка відкрита не всім. Увійдіть ще раз; якщо не допоможе, "
                          "плівку можна дивитися лише в читальні FamilySearch.") from e
        if e.code == 429:
            ra_raw = (e.headers.get("Retry-After") if e.headers else "") or ""
            wait = 600
            if ra_raw.strip().isdigit():
                wait = max(60, min(7200, int(ra_raw.strip())))
            wait += random.randint(60, 120)
            until_str = time.strftime("%H:%M:%S", time.localtime(time.time() + wait))
            msg = f"Завантаження на паузі (FamilySearch 429). Продовжиться о {until_str}."
            raise RateLimited(msg, retry_after=wait) from e
        if e.code == 404:
            raise ValueError("FamilySearch не знає такої плівки. Перевірте номер.") from e
        if 300 <= e.code < 400:
            # where the refused redirect led: the scheme and the host only, the rest of a signed link stays out of the log
            to = (e.headers.get("Location") if e.headers else "") or ""
            u = urlparse(urljoin(url, to))
            if to and u.hostname:
                raise RuntimeError(f"FamilySearch відповів помилкою {e.code}: переспрямування на {u.scheme}://{u.hostname}") from e
        raise RuntimeError(f"FamilySearch відповів помилкою {e.code}") from e
    except (urllib.error.URLError, OSError, http.client.HTTPException) as e:
        raise RuntimeError(f"немає зв'язку з FamilySearch: {getattr(e, 'reason', e)}") from e


def fs_session_ok(cookie: str) -> bool:
    try:
        json.loads(fs_get(f"{DAS}/dgs:007812391", cookie, 30))
        return True
    except (Refused, ValueError, RuntimeError):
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


def fs_pause(stopped) -> None:
    nap(random.uniform(*FS_PAUSE), stopped)
