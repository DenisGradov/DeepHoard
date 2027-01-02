"""Offline check of a FamilySearch download with closed frames: which frames are skipped and when the download stops.
A stand-in answers instead of the site: no request leaves the computer, no account is needed.

Run from the checkout with python -m tools.check_fs_closed.
"""
import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch


class Site:
    """closed: frames refused to everyone. pictures_end / session_ends: from the first request for that frame on, the
    site gives no picture at all / refuses the session everywhere."""

    def __init__(self, fetch, closed=(), pictures_end=None, session_ends=None):
        self.F, self.closed, self.pictures_end, self.session_ends = fetch, set(closed), pictures_end, session_ends
        self.pictures, self.films, self.reached = 0, 0, 0

    def get(self, url, cookie, timeout=90):
        pic = url.endswith("/dist.jpg")
        k = int(url.split("/")[-2][1:]) if pic else 0
        self.pictures, self.films, self.reached = self.pictures + pic, self.films + (not pic), max(self.reached, k)
        gone = self.session_ends is not None and self.reached >= self.session_ends
        no_pictures = self.pictures_end is not None and self.reached >= self.pictures_end
        if gone or (pic and (no_pictures or k in self.closed)):
            raise self.F.LoggedOut("refused")
        return b"\xff\xd8picture" if pic else b"{}"


# name, frames, the site, on the disk before the start -> status, closed frames shown, pictures asked for at most, saved
CASES = [
    ("closed frames among open ones", 30, dict(closed={5, 12, 13, 14, 25}), (), "done", "5, 12-14, 25", 33, 25),
    ("50 closed frames in a row", 70, dict(closed=set(range(6, 56))), (), "done", "6-55", 75, 20),
    ("the film ends in closed frames", 20, dict(closed=set(range(15, 21))), (), "done", "15-20", 22, 14),
    ("the film closed whole", 60, dict(closed=set(range(1, 61))), (), "error", "", 20, 0),
    ("a short film closed whole", 5, dict(closed=set(range(1, 6))), (), "error", "", 5, 0),
    # the site still answers about films, but gives no picture any more (a block): not a run of closed frames
    ("the site stops giving pictures", 60, dict(pictures_end=4), (), "error", "", 5, 3),
    ("the same after a resume", 60, dict(pictures_end=4), (1, 2, 3), "error", "", 2, 3),
    ("the session ends on an open frame", 30, dict(session_ends=10), (), "error", "", 11, 9),
    # frames 4-7 are closed, 8-13 are refused because the session is gone: only the checked one is listed
    ("the session ends inside a closed run", 40, dict(closed=set(range(4, 31)), session_ends=8), (), "error", "4", 16, 3),
]


def main():
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["DEEPHOARD_OUT"] = str(Path(tmp) / "out")
        from deephoard import app
        F = app.F
        for n, (name, frames, kw, have, status, closed, most, saved) in enumerate(CASES):
            site = Site(F, **kw)
            with patch.object(app.Books, "loop", lambda *a: None):
                books = app.Books()
            d = Path(tmp) / f"book{n}"
            d.mkdir()
            for k in have:
                (d / f"000000001_{k:05d}.jpg").write_bytes(b"\xff\xd8")
            b = {"id": "b", "kind": "fs", "film": "000000001", "first": 1, "frames": [f"a{k}" for k in range(1, frames + 1)],
                 "dir": str(d), "status": "queued", "name": "test", "done": 0, "total": frames, "error": ""}
            books.items["b"], books.cookie = b, "session"
            with patch.object(F, "fs_get", site.get), patch.object(F, "fs_pause", lambda stopped, slow=1: None), \
                    patch.object(app, "JOBS", MagicMock(), create=True), patch.object(books, "fs_gone", lambda e: None), \
                    patch.object(books, "save", lambda: None):
                books.run_one(b)
            got = (b["status"], app.frame_ranges(b.get("closed")), len(list(d.glob("*.jpg"))))
            assert got == (status, closed, saved) and site.pictures <= most, (name, got, site.pictures, site.films)
    print(f"ok: {len(CASES)} cases")


if __name__ == "__main__":
    main()
