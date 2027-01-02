"""Offline check of the FamilySearch queue when the site asks to wait (429): who waits, how long, what is asked meanwhile.
The real queue (Books.loop, run_one) and the real requests (fs_get, fs_answer) run. Only the connection and the clock are
stand-ins: no request leaves the computer, no account is needed, weeks of waiting pass in seconds.

Run from the checkout with python -m tools.check_fs_wait.
"""
import email.message
import heapq
import io
import itertools
import json
import os
import random
import re
import tempfile
import threading
import time
import urllib.error
from collections import Counter
from datetime import datetime
from email.utils import formatdate
from pathlib import Path
from unittest.mock import MagicMock, patch

HOUR, DAY, EVER = 3600, 24 * 3600, 1e12
OLD, NEW = "fssessionid=" + "old-session-" * 3, "fssessionid=" + "new-session-" * 3         # no digits: not only "a long key"
LINK = "007654321"                                        # a film the person wants to add
KEY = "AbCdEfGhIjKlMnOpQrStUvWxYz0123"
REASON = "ACCOUNT_IMAGE_REQUEST_LIMIT_EXCEEDED"
DATE, IP4, IP6 = "Fri, 01 Jan 2027 10:20:30 GMT", "203.0.113.77", "2001:db8:85a3::8a2e:370:7334"


class End(BaseException):
    """The time of a scene is over (not an Exception: a download must not take it for its own failure)."""


class Rude(BaseException):
    """The program does what it must not."""


class Clock:
    """Time moved by hand."""

    def __init__(self):
        self.now, self.end, self.plan, self.n = 1_800_000_000.0, EVER, [], itertools.count()

    def at(self, seconds, do):
        """What the person does in so many seconds, whatever the program is busy with at that moment."""
        heapq.heappush(self.plan, (self.now + seconds, next(self.n), do))

    def sleep(self, seconds):
        until = self.now + max(seconds, 0.001)
        while self.plan and self.plan[0][0] <= until:
            t, _, do = heapq.heappop(self.plan)
            self.now = max(self.now, t)
            do()
        self.now = max(self.now, until)
        if self.now >= self.end:
            raise End


class Bell(threading.Event):
    """What a download loop waits for: the waiting moves the clock. Nothing to do and nothing planned: the scene is over."""

    def __init__(self, clock, books):
        super().__init__()
        self.clock, self.books = clock, books

    def wait(self, timeout=None):
        if not self.is_set():
            if not self.clock.plan and not any(b["status"] in ("queued", "running") for b in self.books.items.values()):
                raise End
            self.clock.sleep(timeout)


class Answer(io.BytesIO):
    headers = {"Content-Type": "application/json"}


class Site:
    """Gives `portion` answers, then refuses until `silence` seconds have passed since the last of them. It allows nobody
    to ask before the term it has named is over, or without a session."""

    def __init__(self, clock, portion=12, silence=600, term="600", code=429):
        self.clock, self.portion, self.silence, self.term, self.code = clock, portion, silence, term, code
        self.given, self.last, self.hold = 0, 0.0, 0.0
        self.log = []                                     # [when asked, what, the code of the answer, 0 = no connection]
        self.closed, self.dead = set(), set()             # frames nobody is given; sessions that are over
        self.closed_first = False                         # a closed frame is a 403 also while everything else is a 429
        self.offline = (0, 0)                             # from when until when there is no connection
        self.during = {}                                  # what happens while the answer to this request is on its way

    def open(self, req, timeout=0):
        what, session = req.full_url.replace("/dist.jpg", "").split("/das/v2/")[1], req.get_header("Cookie")
        if self.clock.now < self.hold or "fssessionid=" not in session:
            raise Rude(f"{what} is asked {self.hold - self.clock.now:.0f} s too early, session: {session}")
        line = [self.clock.now, what, 0]
        self.log.append(line)
        self.clock.sleep(0.3)
        self.during.pop(what, lambda: None)()
        now, closed = self.clock.now, what in self.closed
        if self.offline[0] <= now < self.offline[1]:
            raise urllib.error.URLError("getaddrinfo failed")
        if now - self.last >= self.silence:
            self.given = 0
        if session in self.dead:
            line[2] = 401
        elif closed and self.closed_first:
            line[2] = 403
        elif self.given >= self.portion:
            line[2] = self.code
        else:
            self.given, self.last, line[2] = self.given + 1, now, 403 if closed else 200
        if line[2] != 200:
            h = email.message.Message()
            h["Server"], h["Date"], h["Set-Cookie"] = "nginx", DATE, "secret=1"
            h["X-RateLimit-Key"] = f"{session.split('=')[1]} {IP4}"
            if line[2] == self.code and self.term is not None:
                h["Retry-After"] = self.term
                if self.term.isdigit() and len(self.term) < 9:
                    self.hold = max(self.hold, now + float(self.term))
            body = {"reason": REASON, "session": session.split("=")[1], "user": "somebody@example.com", "key": KEY, "ip": IP6}
            raise urllib.error.HTTPError(req.full_url, line[2], f"No {session} {IP4}", h, io.BytesIO(json.dumps(body).encode()))
        if what.endswith("/children"):
            return Answer(json.dumps({"children": [{"apid": f"{what[1:10]}-{k}", "order": k} for k in range(1, 21)]}).encode())
        return Answer(json.dumps({"apid": "A" + what[4:]}).encode() if ":" in what else b"\xff\xd8picture")

    def full(self):
        """The limit is reached now."""
        self.given = EVER

    def asked(self, *codes):
        return [what for _, what, code in self.log if not codes or code in codes]

    def gaps(self):
        t = [line[0] for line in self.log]
        return [b - a for a, b in zip(t, t[1:])]

    def waits(self):
        return [round(g) for g in self.gaps() if g > 300]


def main():
    clock = Clock()
    random.seed(1)
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["DEEPHOARD_OUT"] = str(Path(tmp) / "out")
        from deephoard import app
        F, real_run_one = app.F, app.Books.run_one
        app.APP.mkdir(parents=True, exist_ok=True)

        def run_one(books, b):                            # the real one: only when it is started is looked at
            if books.lane(b) == "fs" and (books.pace.left() or not books.cookie):
                raise Rude("a film is started during the wait or without a sign-in")
            real_run_one(books, b)

        def start():
            """The program is started: it has what is on the disk. Its own threads do nothing, run() takes their place."""
            with patch.object(app.Books, "loop", lambda *a: None):
                books = app.BOOKS = app.Books()
            for lane in books.wake.ev:
                books.wake.ev[lane] = Bell(clock, books)
            return books

        def begin(films=1, frames=20, session=OLD, closed=(), **kw):
            """A new scene: a queue of films and a site. closed: numbers of closed frames in the first film."""
            for f in (app.FS_PACE, app.FS_ANSWERS, app.BOOKS_FILE, app.FS_COOKIE):
                f.unlink(missing_ok=True)
            clock.now, clock.plan, F.ASKED[0] = clock.now + 30 * DAY, [], 0
            if session:
                app.write_private(app.FS_COOKIE, session)
            books, site = start(), Site(clock, **kw)
            for n in range(1, films + 1):
                books.items[f"b{n}"] = {"id": f"b{n}", "kind": "fs", "film": f"{n:09d}", "name": f"film {n}", "first": 1,
                                        "frames": [f"f{n}-{k}" for k in range(1, frames + 1)], "total": frames, "done": 0,
                                        "dir": tempfile.mkdtemp(dir=tmp), "status": "queued", "error": "", "order": n}
            books.save()
            site.closed = {f"f1-{k}" for k in closed}
            F._fs = lambda: site
            return books, site

        def run(books, seconds=10 * DAY, lane="fs"):
            """The real download loop, until this time is over or there is nothing left to do."""
            clock.end = clock.now + seconds
            try:
                books.loop(lane)
            except End:
                pass
            clock.end = EVER

        def expect(books, *status, files=None, closed=None):
            """How the films stand (one word for all, or one for each), frames on the disk, closed frames of the first film."""
            items = list(books.items.values())
            got = [b["status"] for b in items]
            have, shut = sum(len(list(Path(b["dir"]).glob("*.jpg"))) for b in items), items[0].get("closed") or []
            good = got == list(status) * (len(got) if len(status) == 1 else 1) and files in (None, have) and closed in (None, shut)
            assert good, (got, have, shut, [b["error"] for b in items])

        def refusal(call, *args):
            """The text the person sees instead of an answer."""
            try:
                call(*args)
            except ValueError as e:
                return str(e)
            raise AssertionError("no refusal")

        def one_refusal_silences_the_queue():
            books, site = begin(5)
            books.items["w"] = {"id": "w", "kind": "wiki", "name": "w", "dir": tempfile.mkdtemp(dir=tmp), "files": [],
                                "status": "queued", "error": "", "order": 9}
            run(books, 300)
            expect(books, "queued", files=12)
            assert site.asked(429) == ["f1-13"] and len(site.log) == 13 and min(site.gaps()) >= 5, (site.log, site.gaps())
            # every film in line says until when; an agent is told a minute at which the site may be asked again, and in which zone
            assert [bool(x.get("rest")) for x in app.queue_state()] == [True] * 5 + [False]
            told = app.mcp_call("status", {})["list"][0]["familysearch_asks_to_wait_until"]
            assert -1 < datetime.strptime(told, "%Y-%m-%d %H:%M %z").timestamp() - books.pace.until <= 60, (told, books.pace.until)
            run(books, 10, "wiki")                         # the other site does not wait
            expect(books, *["queued"] * 5, "done")
            books.act("b1", "stop")
            books.act("b1", "run")
            etas = []

            def look():
                x = app.queue_state()[0]
                etas.append((x["status"], x["download"].get("eta_s")))
            for s in range(410, 500, 5):
                clock.at(s, look)
            run(books)
            expect(books, "done", files=100)               # everything has come by itself, every frame once
            assert len(site.asked(200)) == len(set(site.asked(200))) == 100
            assert len(site.waits()) == 8 and all(600 <= w <= 660 for w in site.waits()), site.waits()
            assert min(site.gaps()[13:]) >= 7.5, min(site.gaps()[13:])       # the pauses are longer after a refusal
            # no "time left" after a refusal: with the waits it would be wrong many times over
            assert ("running", None) in etas and not [e for s, e in etas if s == "running" and e], etas

        def a_refusal_to_another_request():
            # a link is checked while a film comes: its 429 stops the film too, though the site would still give the frames
            books, site = begin(portion=EVER)

            def limited():
                site.portion = 0
                assert "Спробуйте через 11 хв." in refusal(books.check, "fs", LINK)
                site.portion = EVER
            clock.at(40, limited)
            run(books)
            expect(books, "done", files=20)
            assert len(site.waits()) == 1 and site.waits()[0] <= 660, site.waits()
            # two answers on their way at once: the longer term holds, whichever comes first
            for first, second in (("600", "7200"), ("7200", "600")):
                books, site = begin(portion=4)

                def both():
                    site.term = first
                    refusal(books.check, "fs", LINK)
                    site.term = second
                site.during["f1-5"] = both
                run(books, 3 * HOUR)
                assert site.asked(429)[:2] == ["f1-5", "dgs:" + LINK] and site.waits()[0] >= 7200, (first, second, site.waits())
            # a stop pressed while the 429 is on its way stays a stop
            books, site = begin(portion=4)
            site.during["f1-5"] = lambda: books.act("b1", "stop")
            run(books)
            expect(books, "stopped")
            assert books.pace.left() > 500

        def the_wait_grows_and_is_forgotten():
            # the site names 10 minutes but lets go only after 40: the next refusal starts with what helped
            books, site = begin(frames=60, silence=2400)
            run(books, 1500)
            books = start()                                # started again meanwhile: the wait goes on growing
            run(books)
            expect(books, "done", files=60)
            assert site.waits()[0] < 700 and max(site.waits()) < 1.1 * HOUR and len(site.waits()) <= 6, site.waits()
            assert 2400 <= books.pace.known <= HOUR and min(site.gaps()[-5:]) >= 15, (books.pace.known, site.gaps()[-5:])
            # a day without refusals: the usual pause and the usual term again
            clock.now, n = clock.now + 25 * HOUR, len(site.log)
            for p in Path(books.items["b1"]["dir"]).glob("*.jpg"):
                p.unlink()
            books.act("b1", "run")
            run(books, 2 * HOUR)
            g = site.gaps()[n:]
            assert site.log[n + 12][2] == 429 and max(g[:11]) < 10 and g[12] < 700, g[:13]
            # the computer slept for five hours: a refusal after that is a new one, not the next in a row
            books, site = begin(silence=DAY)
            run(books, 300)
            clock.now += 5 * HOUR
            run(books, 300)
            assert len(site.asked(429)) == 2 and 300 <= books.pace.left() <= 660, books.pace.left()

        def waits_that_bring_nothing():
            # it names 10 minutes and gives nothing for a day: five waits, each about as long as all before it, then the films in
            # line stop and say why. Nothing more is asked, also after another start, until the person says to go on
            books, site = begin(3, silence=DAY)
            books.act("b3", "stop")
            run(books, 3000)
            books = start()                                # started again meanwhile: they are counted on
            run(books)
            expect(books, "stopped", files=12)
            assert ["5 разів поспіль" in b["error"] for b in books.items.values()] == [True, True, False], books.items
            assert len(site.asked(429)) == 6 and site.waits()[0] < 660 and 2.5 * HOUR < sum(site.waits()) < 3.5 * HOUR, site.waits()
            assert 600 <= books.pace.left() <= 660, books.pace.left()      # no longer than the site asks: the person may be in a hurry
            books, n = start(), len(site.log)
            clock.at(DAY / 2, lambda: None)
            run(books)
            assert len(site.log) == n, site.log[n:]
            # one press for all the films stopped so; the one stopped by the person stays. Five more waits, counted from the start
            books.act("b2", "run")
            expect(books, "queued", "queued", "stopped")
            site.last = clock.now
            run(books)
            expect(books, "stopped", files=12)
            assert len(site.asked(429)) == 12, len(site.asked(429))
            # so for a film that is added right after the stop; the others keep their place and their text
            books.films[LINK] = [f"f9-{k}" for k in range(1, 21)]
            books.add_fs(LINK, 1, 20, True)
            run(books)
            expect(books, "stopped", files=12)
            assert len(site.asked(429)) == 18 and all(b["error"] for b in books.items.values() if b["id"] != "b3"), len(site.asked(429))
            site.silence = 600
            books.act("b1", "run")
            run(books)
            expect(books, "done", "done", "stopped", "done", files=60)
            assert not [b for b in books.items.values() if b["error"]], books.items
            # a frame in between, and they are counted anew: many waits in all are not many in a row
            books, site = begin(frames=60, silence=5400)
            run(books)
            expect(books, "done", files=60)
            assert len(site.asked(429)) > 6, len(site.asked(429))
            # it names an hour: each wait is as long as all before it, but never longer than six hours
            books, site = begin(silence=3 * DAY, term="3600")
            run(books)
            expect(books, "stopped")
            assert len(site.waits()) == 5 and 4 * HOUR < site.waits()[3] < 4.6 * HOUR and site.waits()[4] < 6.3 * HOUR, site.waits()
            # the last of them is a stop of the person: it has no text, and a press on this film is for this film only
            books, site = begin(2, silence=DAY)
            run(books, 6000)
            site.during["f1-13"] = lambda: books.act("b1", "stop")
            run(books)
            expect(books, "stopped")
            assert [bool(b["error"]) for b in books.items.values()] == [False, True], books.items
            site.silence = 600
            books.act("b1", "run")
            run(books)
            expect(books, "done", "stopped", files=20)
            # it comes to a link the person wants to add, or to one that is checked just then: the films stop all the same
            books, site = begin(2, silence=DAY)
            clock.at(6000, lambda: refusal(books.check, "fs", LINK))
            run(books)
            expect(books, "stopped", files=12)
            assert site.asked()[-1] == "dgs:" + LINK and len(site.asked(429)) == 6, site.asked(429)
            books, site = begin(2, portion=0)
            books.pace.first, books.pace.tries, books.pace.until = clock.now - HOUR, F.FS_WAITS, clock.now
            site.during["f1-1"] = lambda: refusal(books.check, "fs", LINK)
            run(books)
            expect(books, "stopped", files=0)
            assert len(site.log) == 2 and all(b["error"] for b in books.items.values()), (site.log, books.items)

        def closed_frames():
            # those found before a wait or a stop are not asked for again after it, or a film with many would never end
            books, site = begin(frames=90, closed=range(21, 71))
            site.during["f1-60"] = lambda: (books.act("b1", "stop"), clock.at(100, lambda: books.act("b1", "run")))
            run(books, 2 * DAY)
            expect(books, "done", files=40, closed=[*range(21, 71)])
            again = Counter(what for what in site.asked() if what in site.closed)
            assert max(again.values()) <= 3 and len(site.log) < 125, (again.most_common(3), len(site.log))
            # refused for a while only, just before the 429: they are asked for once more
            books, site = begin(closed=range(5, 10))
            site.during["f1-10"] = lambda: (site.full(), site.closed.intersection_update({"f1-5"}))
            run(books)
            expect(books, "done", files=19, closed=[5])
            # closed for the old session: the new one gets them, also when the program is closed right after the sign-in
            books, site = begin(closed=(4, 5, 6))
            run(books, 300)
            expect(books, "queued", closed=[4, 5, 6])
            site.closed = set()
            books.fs_paste(NEW)
            books = start()
            run(books)
            expect(books, "done", files=20, closed=[])
            # the session ends sooner than they are passed: after a new sign-in only the first is asked for again, the queue goes on
            books, site = begin(2, frames=60, closed=(1, *range(11, 51)))

            def person():
                if not books.cookie:
                    s = f"fssessionid={len(site.dead):040d}"
                    books.fs_paste(s)
                    clock.at(0.6 * HOUR, lambda: site.dead.add(s))
                if any(b["status"] != "done" for b in books.items.values()):
                    clock.at(600, person)
            clock.at(0.6 * HOUR, lambda: (site.dead.add(OLD), person()))
            run(books)
            expect(books, "done", files=79, closed=[1, *range(11, 51)])
            assert len(site.dead) >= 2 and len(site.log) < 250, (len(site.dead), len(site.log))
            # the new one may be of another person, who is given more: the first is open, so the others are asked for too
            books, site = begin(closed=(4, 5, 6), portion=EVER)
            clock.at(100, lambda: site.dead.add(OLD))
            run(books, HOUR)
            expect(books, "error", closed=[4, 5, 6])
            site.closed = set()
            books.fs_paste(NEW)
            run(books)
            expect(books, "done", files=20, closed=[])
            # 19 closed frames and a refusal on the 20th are not a film closed whole; 90 are, and it is given up soon
            books, site = begin(frames=30, closed=range(1, 20), portion=EVER)
            site.during["f1-20"] = site.full
            run(books)
            expect(books, "done", files=11, closed=[*range(1, 20)])
            books, site = begin(frames=90, closed=range(1, 91), portion=5)
            run(books)
            expect(books, "error", files=0, closed=[])
            assert "не пускає" in books.items["b1"]["error"] and books.cookie and len(site.log) <= 45, (books.items, len(site.log))
            # the session ends on the last frame, right after closed ones: that frame is not closed
            books, site = begin(frames=8, closed=(5, 6, 7))
            site.during["f1-8"] = lambda: (site.full(), site.during.update({"f1-8": lambda: site.dead.add(OLD)}))
            run(books, HOUR)
            expect(books, "error")
            books.fs_paste(NEW)
            run(books)
            expect(books, "done", files=5, closed=[5, 6, 7])
            # a closed frame is a 403 also while the site refuses everything else: this is not "it answers again"
            books, site = begin(silence=5400, closed=(13,))
            site.closed_first = True
            run(books)
            expect(books, "done", files=19, closed=[13])
            assert len(site.asked(429)) <= 8 and max(site.waits()) > 1000, site.waits()

        def the_sign_in():
            # it ends: one film says so, nothing more is asked; with a new one all of them go on by themselves
            books, site = begin(4)
            clock.at(200, lambda: site.dead.add(OLD))
            run(books, 5 * HOUR)
            expect(books, "error", *["queued"] * 3, files=12)
            assert not books.cookie and not app.FS_COOKIE.exists() and len(site.log) <= 13 + 3, site.log[13:]
            books.fs_paste(NEW)
            run(books)
            expect(books, "done", files=80)
            # no connection just when it is asked whether the session is over: after the next sign-in the film goes on all the same
            books, site = begin(2, portion=EVER)

            def cut():
                site.offline = (0, clock.now + 1)
            clock.at(40, lambda: (site.dead.add(OLD), site.during.update({"dgs:007812391": cut})))
            run(books)
            expect(books, "error", "error")
            books.fs_paste(NEW)
            run(books)
            expect(books, "done", files=40)
            # another session is pasted while the answer to a frame is on its way, during the check that follows, before it, or while
            # a lost connection is waited out: the refusals were for the old one, those frames are not closed, and the film goes on
            # by itself. Signed out in the middle of a film: no more frames are asked for; after the last one: the film is ready

            def old_ends(then=lambda: None, during=()):
                return lambda: (site.dead.add(OLD), site.during.update(during), then())

            def later(seconds, *do):
                return lambda: [clock.at(seconds * k, f) for k, f in enumerate(do, 1)]

            def sign_in():
                books.fs_paste(NEW)

            def sign_out():
                books.fs_logout()
            for what, do, *shut in (
                    ("f1-3", old_ends(sign_in)), ("f1-3", old_ends(during={"f1-2": sign_in})),
                    ("f1-3", old_ends(during={"dgs:007812391": sign_in})), ("f1-7", old_ends(sign_in)),
                    ("f1-7", old_ends(later(2, sign_in))), ("f1-20", old_ends(later(2, sign_in))),
                    ("f1-7", old_ends(during={"f1-8": lambda: (sign_out(), later(60, sign_in)())})),
                    ("f1-7", later(40, sign_out, sign_in)),
                    ("f1-7", old_ends(during={"f1-8": lambda: (cut(), later(29.5, sign_in)())})),
                    ("f1-19", old_ends(during={"f1-20": lambda: (cut(), later(29.5, sign_in)())}), 18),
                    ("f1-20", old_ends(during={"f1-18": lambda: (cut(), later(29.5, sign_in)())})),
                    ("f1-20", later(2, sign_out)), ("f1-20", later(2, sign_out), 18, 19, 20)):
                shut = shut or [6, 19]
                books, site = begin(closed=shut, portion=EVER)
                site.during[what] = do
                run(books)
                expect(books, "done", files=20 - len(shut), closed=shut)
            # pasted over a live one by a person who is given more: the frames closed for the old one are asked for with the new
            books, site = begin(closed=(4, 5, 6), portion=EVER)
            site.during["f1-9"] = later(2, lambda: (site.closed.clear(), sign_in()), old_ends())
            run(books)
            expect(books, "done", files=20, closed=[])
            assert not site.asked(401), site.log
            # signed out while there is no connection, for a frame or for the check of a closed one: nothing is asked when it is back
            for closed, n in (((), 5), ((6,), 7)):
                books, site = begin(closed=closed)
                lost = {"f1-5": lambda: (cut(), later(10, sign_out)())}
                site.during.update({"f1-6": lambda: site.during.update(lost)} if closed else lost)
                run(books, HOUR)
                expect(books, "queued")
                assert len(site.log) == n, site.log
            # signed out: the films wait, nothing is asked. A sign-in during a wait is kept without a question
            books, site = begin(3)
            run(books, 300)
            books.fs_logout()
            run(books, HOUR)
            expect(books, "queued", files=12)
            books, site = begin(3)
            run(books, 300)
            books.fs_paste(NEW)
            assert len(site.log) == 13 and app.FS_COOKIE.read_text(encoding="utf-8") == NEW
            site.dead = {OLD}
            run(books)
            expect(books, "done", files=60)
            # a 429 to the sign-in itself: kept too, the wait begins. No connection, a broken site: it is not called bad
            books, site = begin(portion=0)
            books.fs_paste(NEW)
            assert books.cookie == NEW and books.pace.left() > 600, (books.cookie, books.pace.left())
            books, site = begin()
            site.offline = (0, clock.now + 60)
            assert "Немає зв'язку" in refusal(books.fs_paste, NEW) and books.cookie == OLD
            site.offline, site.code, site.term, site.portion = (0, 0), 500, None, 0
            assert "помилкою 500" in refusal(books.fs_paste, NEW) and books.cookie == OLD and not books.pace.left()
            # a 429 to the question whether the session has ended: it is not thrown away, the wait begins
            books, site = begin(portion=2, closed=(1,))
            site.closed.add("dgs:007812391")
            run(books, 60)
            expect(books, "error")
            assert books.cookie == OLD and books.pace.left() > 500, (books.cookie, books.pace.left())
            site.closed = set()
            books.fs_paste(NEW)
            run(books)
            expect(books, "done", files=20)

        def no_connection():
            # the computer wakes up, the router restarts: the film waits for the connection
            for gone in (5, 400):
                books, site = begin(3)
                run(books, 300)
                site.offline = (clock.now, books.pace.until + gone)
                run(books)
                expect(books, "done", files=60)
                assert 1 <= len(site.asked(0)) <= 2 + gone / 30, len(site.asked(0))
            # also when it is lost at the check of a closed frame
            books, site = begin(closed=(5,))
            site.during["f1-5"] = lambda: setattr(site, "offline", (clock.now + 0.1, clock.now + 100))
            run(books)
            expect(books, "done", files=19, closed=[5])
            # not for ever, and "stop" is heard at once
            books, site = begin(2)
            site.offline = (clock.now, clock.now + 900)
            run(books)
            expect(books, "error", "done", files=20)
            books, site = begin()
            at, site.offline = clock.now, (clock.now, clock.now + DAY)
            clock.at(45, lambda: books.act("b1", "stop"))
            run(books)
            expect(books, "stopped")
            assert clock.now - at < 50, clock.now - at

        def links_during_the_wait():
            # asked for before the films in line take the whole limit again; then the person's check needs no request
            for when in (200, 40):                         # during the wait; the 429 comes to the check itself
                books, site = begin(frames=60)
                clock.at(when, lambda: (when == 40 and site.full(), refusal(books.check, "fs", LINK)))
                run(books, 900)
                i, n = next(k for k, gap in enumerate(site.gaps(), 1) if gap > 300), len(site.log)        # the first after the wait
                assert site.asked()[i:i + 2] == ["dgs:" + LINK, f"A{LINK}/children"] and site.gaps()[i + 1] >= 5, site.log[i:i + 3]
                assert books.check("fs", LINK) == {"film": LINK, "frames": 20} and len(site.log) == n
                books.add_fs(LINK, 1, 20, True)
                run(books)
                expect(books, "done", files=80)
            # in the last second of the wait: not "in 0 minutes"
            books, site = begin(0)
            books.pace.until = clock.now + 0.5
            assert "через 1 хв." in refusal(books.check, "fs", LINK) and not site.log
            # it is refused too: the wait goes on
            books, site = begin(silence=1300)
            clock.at(200, lambda: refusal(books.check, "fs", LINK))
            run(books)
            expect(books, "done", files=20)
            assert site.asked(429).count("dgs:" + LINK) == 2, site.asked(429)
            # signed out while the first is asked for: the second one and the films wait for the next sign-in
            books, site = begin()
            other = LINK[:-1] + "9"
            clock.at(200, lambda: [refusal(books.check, "fs", x) for x in (LINK, other)])
            site.during["dgs:" + LINK] = books.fs_logout
            run(books, DAY)
            expect(books, "queued", files=12)
            n = len(site.log)
            assert site.asked()[-1] == f"A{LINK}/children", site.log[-3:]
            books.fs_paste(NEW)
            run(books)
            expect(books, "done", files=20)
            assert site.asked()[n + 1] == "dgs:" + other, site.log[n:n + 3]
            # no films in line: nobody is in the way of the person, nothing is asked by itself
            books, site = begin(0, portion=0)
            refusal(books.check, "fs", LINK)
            clock.at(3 * HOUR, lambda: None)
            run(books)
            assert len(site.log) == 1, site.log

        def the_log():
            # the answer word for word, how many requests and frames it came after, and nothing of the sign-in
            address = f"https://www.familysearch.org/en/records/images/search-results?dgs={LINK}&key={KEY}"
            books, site = begin(2, closed=(5,), silence=1300)
            clock.at(300, lambda: refusal(books.check, "fs", address))
            run(books)
            text = app.FS_ANSWERS.read_text(encoding="utf-8")
            lines = [json.loads(line) for line in text.splitlines()]
            ends = [i for i, line in enumerate(site.log) if line[2] == 429]
            assert len(lines) == len(ends) and 0 in [line["frames_since_last_wait"] for line in lines], (len(ends), lines)
            for a, b, line in zip([-1] + ends, ends, lines):
                frames = {what for _, what, code in site.log[a + 1:b] if what[0] == "f" and code in (200, 403)}
                assert line["requests"] == b - a and line["frames_since_last_wait"] == len(frames), (line, b - a, frames)
                assert line["code"] == 429 and line["headers"]["Retry-After"] == "600" and REASON in line["text"], line
                assert "set-cookie" in line["other_headers"] and line["in_seconds"] >= 5 * len(frames) - 5, line
                assert line["headers"]["Date"] == DATE and datetime.strptime(line["at"], "%Y-%m-%d %H:%M:%S %z"), line
            shut = ("secret", KEY, "old-session", "somebody", "example.com", IP4, "2001", "7334")
            assert not [s for s in shut if s in text], text
            assert "FamilySearch: its last refusals" in app.logs_text() and REASON in app.logs_text()
            # a link is named by its number only: the pasted address may hold anything
            books, site = begin(0, portion=0)
            refusal(books.check, "fs", address)
            text = app.FS_ANSWERS.read_text(encoding="utf-8")
            assert json.loads(text)["what"] == LINK and KEY not in text, text

        def odd_terms():
            for term, low, high in ((None, 1800, 1900), ("", 1800, 1900), ("soon", 1800, 1900), ("0", 600, 660), ("3", 600, 660),
                                    ("43200", 43200, 44600), ("9" * 11, 1800, 1900), ("9" * 400, 1800, 1900),
                                    ("in 15 minutes", 890, 940), ("Thu, 01 Jan 1970 00:00:00 GMT", 600, 660),
                                    ("Fri, 31 Dec 9999 23:59:59 GMT", 1800, 1900)):
                books, site = begin(2, portion=0, silence=EVER, term=term)
                if term == "in 15 minutes":
                    site.term = formatdate(clock.now + 900, usegmt=True)
                run(books, 20)
                expect(books, "queued")
                wait = books.pace.until - site.log[0][0]
                assert low <= wait <= high and len(site.log) == 1, (term, wait, len(site.log))
            # the same said with a 503: the site is under repair
            books, site = begin(2, code=503, term="900")
            run(books)
            expect(books, "done", files=40)

        def another_start():
            # the program is closed during the wait and in the middle of a film: it goes on from there, and not too early
            books, site = begin(2)
            run(books, 300)
            until = books.pace.until
            books = start()
            expect(books, "queued")
            assert books.pace.until == until
            run(books, until - clock.now + 30)
            expect(books, "running", "queued")
            books = start()
            run(books)
            expect(books, "done", files=40)
            # films stopped at this refusal by version 2.8 go on by themselves, other errors stay; without a sign-in they wait
            for session, want, asked in ((OLD, "done", 21), ("", "queued", 0)):
                books, site = begin(2, session=session)
                books.items["b1"].update(status="error", error="FamilySearch просить зупинитися (забагато запитів).")
                books.items["b2"].update(status="error", error="FamilySearch не знає такої плівки.")
                books.save()
                books = start()
                run(books, 5 * HOUR)
                expect(books, want, "error")
                assert len(site.log) == asked, len(site.log)
            # films it stopped at the end of the session go on after the next sign-in. One that is closed whole is asked for
            # once: what this version has found out is not asked again after every start
            books, site = begin(4, frames=25, session="", portion=EVER, closed=range(1, 26))
            for b, text in zip(books.items.values(), ("не пускає: вхід застарів або ця плівка відкрита не всім. Увійдіть ще раз.",
                                                      "віддав не знімок, а сторінку входу. Увійдіть ще раз.",
                                                      "просить увійти знову. Натисніть «Увійти у FamilySearch».",
                                                      "відповів помилкою 500")):
                b.update(status="error", error="FamilySearch " + text)
            books.save()
            for asked in (1 + 23 + 50, 1):                 # the sign-in itself, the closed film, two open ones; only the sign-in
                books, n = start(), len(site.log)
                books.fs_paste(NEW)
                run(books)
                expect(books, "error", "done", "done", "error", files=50)
                assert len(site.log) - n == asked, (len(site.log) - n, asked)
                books.fs_logout()
            # a damaged file of the wait is not a reason to stand still, nor is a clock set a year back
            app.FS_PACE.write_text("{", encoding="utf-8")
            assert F.FsPace(app.FS_PACE).left() == 0
            books, site = begin()
            run(books, 300)
            clock.now -= 365 * DAY
            site.last, site.hold = site.last - 365 * DAY, site.hold - 365 * DAY         # the site has a clock of its own
            run(books, 2 * HOUR)
            expect(books, "done", files=20)

        def the_page():
            page = app.PAGE.read_text(encoding="utf-8")
            # films wait in a search that is not the one shown: quitting and closing the window warn of it all the same
            books, site = begin(2)
            state = object.__new__(app.Handler)
            state.path, state.local, state.authed, state.js = "/api/state", lambda: True, lambda: True, lambda d, *code: d
            with patch.object(app, "DEVICE", MagicMock()), patch.dict(app.SETTINGS.data, home_books=[]):
                for seconds, want in ((5, False), (300, True), (DAY, False)):
                    run(books, seconds)
                    told = state.do_GET()
                    assert told.get("fs_rest") is want and told.get("queue") == [], (seconds, told)
                books.pace.until = clock.now + 600         # the site has asked to wait, but no film does
                assert state.do_GET()["fs_rest"] is False
            assert re.search(r"function work\(\) {[^}]*\bS\.fs_rest\b", page)
            # what the person is told instead of an answer is in both other languages of the page
            lines = re.findall(r"\[/(.+?)/, '(.+?)', '(.+?)'\]", page)
            for left in (600, 5 * HOUR, 0):
                books.pace.until = clock.now + left
                text = refusal(books.check, "fs", LINK) if left else books.fs_vain()
                assert [1 for rule, *other in lines if re.search(rule, text) and all("$1" in t for t in other)], (text, lines)
            assert re.search(r"ERR_EN\.forEach\([^;]*p\[LANG\] \|\| p\[1\]", page)
            assert "y.status === 'stopped' && y.error" in page and "|| why(x)" in page       # why the program itself has stopped films

        scenes = (one_refusal_silences_the_queue, a_refusal_to_another_request, the_wait_grows_and_is_forgotten,
                  waits_that_bring_nothing, closed_frames, the_sign_in, no_connection, links_during_the_wait, the_log, odd_terms, another_start, the_page)
        with patch("time.time", lambda: clock.now), patch("time.sleep", clock.sleep), patch.object(F, "_fs", None), \
                patch.object(app.Books, "run_one", run_one), patch.multiple(app, create=True, JOBS=MagicMock(), INSTALL=MagicMock(),
                                                                            LATIN_SETUP=MagicMock(), POWER=MagicMock()):
            for f in scenes:
                f()
    print(f"ok: {len(scenes)} scenes")


if __name__ == "__main__":
    main()
