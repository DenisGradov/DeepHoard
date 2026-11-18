#!/usr/bin/env python3
"""Live panel of the DeepHoard whole-library scan, with the power regulator.

    python -m deephoard.scan_panel                 # loop: rewrite <library>/scan_live.js every 30 s, serve the panel
    python -m deephoard.scan_panel --once
    python -m deephoard.scan_panel --runs <dir> --runs <dir2>

The panel page is <library>/panel.html, served at http://localhost:8768/ (only on 127.0.0.1); the buttons
"Пауза / Тихо / Половина / Максимум" set the power level (power.py) that the running scan obeys. Opened as a file,
the page shows the numbers but cannot switch the level. The page text is in Russian.

Where the numbers come from (read only, nothing is computed on a GPU):
  * films and the download stage: <library>/films/<film>/status.json (frames done / total), titles from
    <library>/films.json
  * the scan: every --runs directory (default: <out>/scan and DEEPHOARD_EXTRA_RUNS), in either layout
        <runs>/<film>/<film>.run.jsonl  (+ <film>.boxes.jsonl, DONE)   a layout for runs copied from another machine
        <runs>/runs/<film>.jsonl                                       search.py layout (--tag ...)
    one row per frame: {"frame", "n_lines", "q": {surname: {"score", "score_v4", ...}}}. Run files are read
    incrementally (only the bytes added since the last pass), so films that are being scanned move live.
  * thresholds of "found": weights_v3.json threshold_5pct / threshold_2pct (page score at 5 % / 2 % false alarms).
Stages of a film: downloaded -> lines marked (boxes file) -> read and checked (run rows) -> done.
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from collections import deque
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import config
from . import power as SP
from . import scope as SC  # which surname counts on which film

WEIGHTS = config.WEIGHTS
DEFAULT_RUNS = [*config.EXTRA_RUNS, config.OUT / "scan"]
QUERIES = config.QUERIES   # surnames shown in the panel (all, if the file is missing)
KEEP_TOP = 300     # best hits kept per film for the feed


class RunFile:
    """One film's run file, parsed incrementally."""

    def __init__(self, path: Path):
        self.path = path
        self.offset = 0
        self.frames = 0
        self.lines = 0
        self.q: dict[str, list[int]] = {}      # surname -> [frames >= thr5, frames >= thr2]
        self.hits: list[tuple] = []            # (score, frame, surname, form)
        self.mtime = 0.0

    def update(self, thr5: float, thr2: float) -> None:
        try:
            st = self.path.stat()
        except OSError:
            return
        if st.st_size < self.offset:           # file was rewritten: start again
            self.__init__(self.path)
        self.mtime = st.st_mtime
        if st.st_size == self.offset:
            return
        with self.path.open("rb") as f:
            f.seek(self.offset)
            data = f.read()
        end = data.rfind(b"\n")
        if end < 0:
            return
        self.offset += end + 1
        for raw in data[:end].split(b"\n"):
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except ValueError:
                continue
            self.frames += 1
            self.lines += int(row.get("n_lines") or 0)
            for sn, d in (row.get("q") or {}).items():
                s = d.get("score_v4", d.get("score"))
                if s is None:
                    continue
                c = self.q.setdefault(sn, [0, 0])
                if s >= thr5:
                    c[0] += 1
                    self.hits.append((round(float(s), 3), row.get("frame", ""), sn, d.get("alt_form") if d.get("by_alt") else d.get("form")))
                    if s >= thr2:
                        c[1] += 1
        if len(self.hits) > KEEP_TOP * 3:
            self.hits = sorted(self.hits, reverse=True)[:KEEP_TOP]


class Counter:
    """Line count of a growing jsonl file (boxes: one row per panel)."""

    def __init__(self):
        self.seen: dict[str, tuple[int, int]] = {}

    def count(self, path: Path) -> int:
        try:
            size = path.stat().st_size
        except OSError:
            return 0
        key = str(path)
        old_size, old_n = self.seen.get(key, (0, 0))
        if size == old_size:
            return old_n
        if size < old_size:
            old_size, old_n = 0, 0
        n = old_n
        with path.open("rb") as f:
            f.seek(old_size)
            while True:
                chunk = f.read(1 << 22)
                if not chunk:
                    break
                n += chunk.count(b"\n")
        self.seen[key] = (size, n)
        return n


def find_runs(roots: list[Path]) -> dict[str, dict]:
    """dgs -> {run, boxes, done} over both layouts."""
    out: dict[str, dict] = {}
    for root in roots:
        if not root.is_dir():
            continue
        tool = root / "runs"
        if tool.is_dir():
            bdir = root.parent / "rfdetr_boxes"
            for p in tool.glob("*.jsonl"):
                if p.stem.isdigit():
                    b = bdir / p.name
                    out.setdefault(p.stem, {"run": p, "boxes": b if b.exists() else None, "done": None, "root": root})
            if bdir.is_dir():
                for b in bdir.glob("*.jsonl"):
                    if b.stem.isdigit():
                        out.setdefault(b.stem, {"run": None, "boxes": b, "done": None, "root": root})
        for d in root.iterdir():
            if d.is_dir() and d.name.isdigit():
                run = d / f"{d.name}.run.jsonl"
                boxes = d / f"{d.name}.boxes.jsonl"
                if run.exists() or boxes.exists():
                    out[d.name] = {"run": run if run.exists() else None, "boxes": boxes if boxes.exists() else None,
                                   "done": (d / "DONE").exists(), "root": root}
    return out


def load_films(root: Path) -> dict[str, dict]:
    films: dict[str, dict] = {}
    try:
        for f in json.loads((root / "films.json").read_text(encoding="utf-8")):
            films[str(f["dgs"])] = {"title": f.get("title") or f["dgs"], "group": f.get("group") or "",
                                    "total": int(f.get("frame_count") or f.get("declared_frames") or 0), "down": 0}
    except (OSError, ValueError, KeyError):
        pass
    fdir = root / "films"
    if fdir.is_dir():
        for d in os.scandir(fdir):
            if not d.is_dir():
                continue
            f = films.setdefault(d.name, {"title": d.name, "group": "", "total": 0, "down": 0})
            try:
                st = json.loads(Path(d.path, "status.json").read_text(encoding="utf-8"))
                fr = st.get("frames") or {}
                f["down"] = int(fr.get("done") or 0)
                if fr.get("total"):
                    f["total"] = int(fr["total"])
            except (OSError, ValueError):
                pass
    return films


def download_hint(root: Path) -> tuple[int, int]:
    """Optional totals (frames, films) from a downloader's <library>/live.js ("window.X = {frames_total, films_total}"),
    which may know films that have not started; (0, 0) without it."""
    try:
        txt = (root / "live.js").read_text(encoding="utf-8")
        d = json.loads(txt[txt.index("{"):].rstrip().rstrip(";"))
        return int(d.get("frames_total") or 0), int(d.get("films_total") or 0)
    except (OSError, ValueError):
        return 0, 0


def build(root: Path, roots: list[Path], state: dict) -> dict:
    w = json.loads(WEIGHTS.read_text(encoding="utf-8"))
    thr5, thr2 = float(w["threshold_5pct"]), float(w["threshold_2pct"])
    films = load_films(root)
    runs = find_runs(roots)
    rf: dict[str, RunFile] = state.setdefault("rf", {})
    cnt: Counter = state.setdefault("cnt", Counter())
    now = time.time()

    try:
        want = {x.strip().lower() for x in QUERIES.read_text(encoding="utf-8-sig").splitlines() if x.strip() and not x.startswith("#")}
    except OSError:
        want = set()
    sc = SC.scope()
    drv: dict = {}                      # films the scan driver (scan_all.py) has finished: frames without lines have no row
    for root_ in roots:
        try:
            drv.update(json.loads((root_ / "scan_all_state.json").read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
    per_q: dict[str, list[int]] = {}
    rows, hits = [], []
    tot = {"films": len(films), "frames": 0, "down": 0, "seg": 0, "scan": 0, "lines": 0,
           "films_down": 0, "films_seg": 0, "films_scan": 0}
    for dgs in sorted(set(films) | set(runs)):
        f = films.get(dgs) or {"title": dgs, "group": "", "total": 0, "down": 0}
        r = runs.get(dgs)
        scan = seg = lines = 0
        mtime = 0.0
        fq: dict[str, list[int]] = {}
        if r and r["run"]:
            key = str(r["run"])
            if key not in rf:
                rf[key] = RunFile(r["run"])
            x = rf[key]
            x.update(thr5, thr2)
            scan, lines, mtime = x.frames, x.lines, x.mtime
            ok = {sn for sn in x.q if (not want or sn in want) and SC.allowed(sn, f["title"], sc)}
            fq = {sn: c for sn, c in x.q.items() if sn in ok}
            hits.extend((h[0], h[1], h[2], h[3], dgs, mtime) for h in x.hits if h[2] in ok)
        total = max(f["total"], f["down"], scan)
        if r and r["boxes"]:
            seg = min(total, (cnt.count(r["boxes"]) + 1) // 2)       # two panels per frame
            try:
                mtime = max(mtime, r["boxes"].stat().st_mtime)
            except OSError:
                pass
        seg = max(seg, scan)
        down = max(f["down"], seg)
        done = bool(total) and scan >= total or bool(r and r["done"]) or bool(drv.get(dgs, {}).get("done") and scan)
        if done:
            scan = seg = total
        stage = "done" if done else "scan" if scan else "seg" if seg else "down" if down >= total > 0 else "load" if down else "wait"
        for sn, c in fq.items():
            p = per_q.setdefault(sn, [0, 0, 0])
            p[0] += c[0]
            p[1] += c[1]
            p[2] += 1 if c[0] else 0
        tot["frames"] += total
        tot["down"] += down
        tot["seg"] += seg
        tot["scan"] += scan
        tot["lines"] += lines
        tot["films_down"] += 1 if total and down >= total else 0
        tot["films_seg"] += 1 if total and seg >= total else 0
        tot["films_scan"] += 1 if done else 0
        rows.append({"dgs": dgs, "title": f["title"], "group": f["group"], "total": total, "down": down, "seg": seg,
                     "scan": scan, "stage": stage, "mtime": mtime, "f5": sum(c[0] for c in fq.values()),
                     "f2": sum(c[1] for c in fq.values())})

    hint = download_hint(root)
    tot["frames"] = max(tot["frames"], hint[0])
    tot["films"] = max(tot["films"], hint[1])
    hist: deque = state.setdefault("hist", deque(maxlen=400))
    hist.append((now, tot["scan"]))

    def speed(span: float) -> float:
        old = [h for h in hist if now - h[0] <= span]
        if len(old) < 2 or old[-1][0] - old[0][0] < 20:
            return 0.0
        return (old[-1][1] - old[0][1]) / (old[-1][0] - old[0][0]) * 60

    hits.sort(key=lambda h: (-h[5], -h[0]))
    title = {r["dgs"]: r["title"] for r in rows}
    return {
        "generated": now, "power": SP.level(), "root": str(root), "runs": [str(p) for p in roots if p.is_dir()],
        "thr5": thr5, "thr2": thr2, "tot": tot, "speed1": round(speed(180), 1), "speed10": round(speed(900), 1),
        "spark": [[round(h[0]), h[1]] for h in list(hist)[-120:]],
        "queries": sorted(([sn, c[0], c[1], c[2]] for sn, c in per_q.items()), key=lambda x: (-x[2], -x[1], x[0])),
        "active": [r for r in rows if r["stage"] in ("scan", "seg") and now - (r["mtime"] or 0) < 1800],
        "last_done": sorted((r for r in rows if r["stage"] == "done"), key=lambda r: -r["mtime"])[:12],
        "hits": [{"s": h[0], "frame": h[1], "q": h[2], "form": h[3] or "", "title": title.get(h[4], h[4])} for h in hits[:60]],
        "films": rows,
    }


HTML = r"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DeepHoard — панель</title>
<style>
:root { color-scheme: dark; --bg:#111315; --panel:#191c1f; --line:#2b3035; --text:#edf0f2; --muted:#9ba3aa; --ok:#67c587; --warn:#d6a85f; --bad:#e0736b; --dim:#272c30; --s1:#3d5a73; --s2:#5f8fb3; --s3:#67c587; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--text); font:15px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif; }
main { max-width:1180px; margin:0 auto; padding:28px 16px 48px; }
header { display:flex; align-items:end; justify-content:space-between; gap:20px; margin-bottom:22px; flex-wrap:wrap; }
h1 { margin:0; font-size:22px; font-weight:650; }
h2 { font-size:15px; margin:0 0 10px; font-weight:600; }
a { color:inherit; }
.muted { color:var(--muted); }
.num { font-variant-numeric:tabular-nums; }
.pulse { display:inline-flex; align-items:center; gap:8px; color:var(--muted); font-size:13px; }
.dot { width:9px; height:9px; border-radius:50%; background:var(--ok); }
.dot.live { animation:beat 1.6s ease-in-out infinite; }
.dot.stale { background:var(--warn); } .dot.dead { background:var(--bad); }
@keyframes beat { 0%,100% { opacity:1; transform:scale(1); } 50% { opacity:.35; transform:scale(.7); } }
@media (prefers-reduced-motion:reduce) { .dot.live { animation:none; } .bar > i { transition:none !important; } }
.hero { display:grid; grid-template-columns:minmax(250px,1fr) 2fr; gap:14px; }
.panel { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:18px 20px; min-width:0; }
.label { color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.08em; }
.big { font-size:52px; line-height:1; font-weight:700; letter-spacing:-2px; margin:8px 0 8px; }
.bar { position:relative; height:14px; background:var(--dim); border-radius:7px; overflow:hidden; margin:14px 0 8px; }
.bar > i { position:absolute; left:0; top:0; height:100%; width:0; transition:width .4s linear; }
.bar > i.s1 { background:var(--s1); } .bar > i.s2 { background:var(--s2); } .bar > i.s3 { background:var(--s3); }
.legend { display:flex; gap:16px; flex-wrap:wrap; font-size:13px; color:var(--muted); }
.legend b { display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:6px; }
.stages { display:grid; grid-template-columns:repeat(3,1fr); gap:14px; margin-top:14px; }
.stage .bar { height:8px; margin:10px 0 6px; }
.stage .n { font-size:20px; font-weight:650; margin-top:4px; }
.stats { display:grid; grid-template-columns:repeat(4,1fr); gap:1px; background:var(--line); border:1px solid var(--line); border-radius:10px; overflow:hidden; margin-top:14px; }
.stat { background:var(--panel); padding:16px 18px; min-width:0; }
.value { font-size:24px; font-weight:650; margin-top:4px; }
.sub { color:var(--muted); font-size:13px; margin-top:2px; }
section { margin-top:20px; }
.cols { display:grid; grid-template-columns:3fr 2fr; gap:14px; align-items:start; }
.scroll { overflow-x:auto; } .tall { max-height:420px; overflow:auto; }
table { width:100%; border-collapse:collapse; }
th,td { padding:8px 10px; border-bottom:1px solid var(--line); text-align:left; vertical-align:middle; white-space:nowrap; }
tr:last-child td { border-bottom:0; }
th { color:var(--muted); font-size:12px; font-weight:600; position:sticky; top:0; background:var(--panel); }
td.r, th.r { text-align:right; }
td.title { white-space:normal; min-width:220px; }
.cols td.title { min-width:0; }
.tag { display:inline-block; padding:1px 8px; border-radius:9px; font-size:12px; background:var(--dim); color:var(--muted); }
.tag.ok { color:var(--ok); } .tag.warn { color:var(--warn); } .tag.blue { color:#8fbde0; }
.mini { display:inline-block; width:70px; height:6px; background:var(--dim); border-radius:3px; overflow:hidden; vertical-align:middle; margin-right:8px; }
.mini > i { display:block; height:100%; background:var(--ok); }
svg { display:block; width:100%; height:90px; }
.power { display:flex; align-items:center; gap:18px; flex-wrap:wrap; }
.seg { display:inline-flex; border:1px solid var(--line); border-radius:8px; overflow:hidden; }
.seg button { background:var(--dim); color:var(--muted); border:0; border-right:1px solid var(--line); padding:8px 18px; font:inherit; cursor:pointer; }
.seg button:last-child { border-right:0; }
.seg button:hover { color:var(--text); }
.seg button.on { background:var(--ok); color:#0d1a12; font-weight:650; }
.seg button:disabled { cursor:default; opacity:.5; }
select { background:var(--dim); color:var(--text); border:1px solid var(--line); border-radius:6px; padding:4px 8px; font:inherit; }
footer { margin-top:18px; color:var(--muted); font-size:13px; }
@media(max-width:860px) { .hero,.cols,.stages { grid-template-columns:1fr; } .stats { grid-template-columns:repeat(2,1fr); } .big { font-size:42px; } }
</style>
</head>
<body><main>
<header>
  <div><h1>DeepHoard — панель</h1><div class="muted" id="subtitle">—</div></div>
  <div class="pulse"><span class="dot" id="dot"></span><span id="fresh">жду данные…</span></div>
</header>

<div class="hero">
  <div class="panel"><div class="label">Осталось просканировать</div><div class="big num" id="leftPct">—</div><div class="muted num" id="leftFrames">—</div></div>
  <div class="panel"><div class="label">Общий прогресс по этапам</div>
    <div class="bar"><i class="s1" id="b1"></i><i class="s2" id="b2"></i><i class="s3" id="b3"></i></div>
    <div class="num" id="progress">—</div><div class="sub num" id="eta">—</div>
    <div class="legend" style="margin-top:10px"><span><b style="background:var(--s1)"></b>скачано</span><span><b style="background:var(--s2)"></b>строки размечены</span><span><b style="background:var(--s3)"></b>прочитано и проверено</span></div>
  </div>
</div>

<div class="stages">
  <div class="panel stage"><div class="label">Этап 1 · скачивание</div><div class="n num" id="st1">—</div><div class="bar"><i class="s1" id="sb1"></i></div><div class="sub num" id="ss1">—</div></div>
  <div class="panel stage"><div class="label">Этап 2 · разметка строк</div><div class="n num" id="st2">—</div><div class="bar"><i class="s2" id="sb2"></i></div><div class="sub num" id="ss2">—</div></div>
  <div class="panel stage"><div class="label">Этап 3 · чтение и проверка</div><div class="n num" id="st3">—</div><div class="bar"><i class="s3" id="sb3"></i></div><div class="sub num" id="ss3">—</div></div>
</div>

<div class="panel power" style="margin-top:14px"><div class="label">Мощность сканера</div>
  <div class="seg" id="power"><button data-l="pause">Пауза</button><button data-l="low">Тихо</button><button data-l="half">Половина</button><button data-l="max">Максимум</button></div>
  <div class="sub" id="powerNote">—</div></div>

<div class="stats">
  <div class="stat"><div class="label">Скорость сейчас</div><div class="value num" id="speed1">—</div><div class="sub num" id="speed10">—</div></div>
  <div class="stat"><div class="label">Плёнки готовы</div><div class="value num" id="films">—</div><div class="sub num" id="filmsSub">—</div></div>
  <div class="stat"><div class="label">Находки</div><div class="value num" id="found">—</div><div class="sub num" id="foundSub">—</div></div>
  <div class="stat"><div class="label">Прочитано строк</div><div class="value num" id="lines">—</div><div class="sub num" id="linesSub">—</div></div>
</div>

<section class="panel"><h2>Просканировано кадров за время работы панели</h2><svg id="spark" viewBox="0 0 600 90" preserveAspectRatio="none" role="img" aria-label="График хода сканирования"></svg><div class="sub num" id="sparkNote"></div></section>

<section class="cols">
  <div class="panel"><h2>Находки по фамилиям</h2><div class="scroll tall"><table><thead><tr><th>Фамилия</th><th class="r">кадров, уверенно</th><th class="r">кадров, всего</th><th class="r">плёнок</th></tr></thead><tbody id="queries"></tbody></table></div><div class="sub">«Всего» — оценка выше порога 5 % ложных, «уверенно» — выше порога 2 %. Это кандидаты: каждую находку сверяют по изображению.</div></div>
  <div class="panel"><h2>Свежие находки</h2><div class="scroll tall"><table><tbody id="hits"></tbody></table></div></div>
</section>

<section class="cols">
  <div class="panel"><h2>Сейчас в работе</h2><div class="scroll"><table><thead><tr><th>Плёнка</th><th>Название</th><th>Этап</th><th>Ход</th></tr></thead><tbody id="active"></tbody></table></div></div>
  <div class="panel"><h2>Только что готовы</h2><div class="scroll"><table><tbody id="lastDone"></tbody></table></div></div>
</section>

<section class="panel"><h2>Все плёнки <select id="filter"><option value="">все этапы</option><option value="done">готовы</option><option value="scan">читаются</option><option value="seg">размечаются</option><option value="down">скачаны, ждут</option><option value="load">качаются</option><option value="wait">не начаты</option></select></h2>
<div class="scroll tall"><table><thead><tr><th>Плёнка</th><th>Название</th><th class="r">Кадры</th><th>Этап</th><th>Ход</th><th class="r">Находки</th></tr></thead><tbody id="all"></tbody></table></div></section>

<footer id="foot"></footer>
</main>
<script>
(function () {
  var D = null, got = 0;
  var $ = function (id) { return document.getElementById(id); };
  var nf = new Intl.NumberFormat('ru-RU');
  function n(x) { return nf.format(Math.round(x)); }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); }
  function cap(s) { return s ? s.charAt(0).toUpperCase() + s.slice(1) : s; }
  function pc(a, b) { return b ? Math.min(100, a / b * 100) : 0; }
  function p2(x) { return x.toFixed(2).replace('.', ',') + '%'; }
  function dur(s) {
    if (!(s >= 0) || !isFinite(s)) return '—';
    s = Math.round(s);
    var d = Math.floor(s / 86400), h = Math.floor(s % 86400 / 3600), m = Math.floor(s % 3600 / 60);
    if (d) return d + ' д ' + h + ' ч';
    if (h) return h + ' ч ' + m + ' мин';
    if (m) return m + ' мин';
    return s + ' с';
  }
  function clock(ts) {
    var d = new Date(ts * 1000), today = new Date();
    var hm = d.toLocaleTimeString('ru-RU', { hour: '2-digit', minute: '2-digit' });
    return d.toDateString() === today.toDateString() ? 'сегодня в ' + hm : d.toLocaleDateString('ru-RU', { day: 'numeric', month: 'long' }) + ' в ' + hm;
  }
  var STAGE = { done: ['готова', 'ok'], scan: ['читается', 'blue'], seg: ['размечается', 'blue'], down: ['скачана, ждёт', ''], load: ['качается', 'warn'], wait: ['не начата', ''] };
  function tag(st) { var s = STAGE[st] || [st, '']; return '<span class="tag ' + s[1] + '">' + s[0] + '</span>'; }
  function mini(done, total) { var p = pc(done, total); return '<span class="mini"><i style="width:' + p.toFixed(1) + '%"></i></span>' + p.toFixed(0) + '%'; }
  function prog(f) { return f.stage === 'load' || f.stage === 'wait' ? mini(f.down, f.total) : f.stage === 'seg' ? mini(f.seg, f.total) : mini(f.scan, f.total); }
  function pull() {
    var s = document.createElement('script');
    s.src = 'scan_live.js?' + Date.now();
    s.onload = function () { s.remove(); if (window.DH_SCAN && (!D || window.DH_SCAN.generated !== D.generated)) { D = window.DH_SCAN; got = Date.now() / 1000; render(); } };
    s.onerror = function () { s.remove(); };
    document.head.appendChild(s);
  }
  function films() {
    var want = $('filter').value;
    $('all').innerHTML = D.films.filter(function (f) { return !want || f.stage === want; }).map(function (f) {
      return '<tr><td class="num">' + esc(f.dgs) + '</td><td class="title">' + esc(f.title) + '</td><td class="r num">' + n(f.total) + '</td><td>' + tag(f.stage) + '</td><td class="num">' + prog(f) + '</td><td class="r num">' + (f.scan ? n(f.f2) + ' / ' + n(f.f5) : '—') + '</td></tr>';
    }).join('') || '<tr><td colspan="6" class="muted">Нет плёнок на этом этапе</td></tr>';
  }
  function render() {
    var T = D.tot, total = T.frames;
    $('subtitle').textContent = D.root + ' · ' + T.films + ' плёнок · ' + n(total) + ' кадров';
    var left = Math.max(0, total - T.scan);
    $('leftPct').textContent = p2(pc(left, total));
    $('leftFrames').textContent = '≈' + n(left) + ' кадров';
    $('b1').style.width = pc(T.down, total) + '%'; $('b2').style.width = pc(T.seg, total) + '%'; $('b3').style.width = pc(T.scan, total) + '%';
    $('progress').textContent = n(T.scan) + ' из ≈' + n(total) + ' кадров · ' + p2(pc(T.scan, total)) + ' готово';
    var rate = D.speed10 || D.speed1;
    $('eta').textContent = rate > 0 ? 'скачанное досканируется через ≈' + dur((T.down - T.scan) / rate * 60) + ' · всё — ' + clock(D.generated + left / rate * 60) : 'сканирование сейчас не идёт: новых кадров в файлах прогона нет';
    [['1', T.down, T.films_down], ['2', T.seg, T.films_seg], ['3', T.scan, T.films_scan]].forEach(function (s) {
      $('st' + s[0]).textContent = p2(pc(s[1], total));
      $('sb' + s[0]).style.width = pc(s[1], total) + '%';
      $('ss' + s[0]).textContent = n(s[1]) + ' кадров · ' + s[2] + ' плёнок целиком';
    });
    $('speed1').textContent = n(D.speed1) + ' кадр/мин';
    $('speed10').textContent = 'среднее за 15 мин: ' + n(D.speed10) + ' в минуту';
    $('films').textContent = T.films_scan + ' / ' + T.films;
    $('filmsSub').textContent = 'в работе ' + D.active.length + ' · ждут скана ' + Math.max(0, T.films_down - T.films_scan - D.active.length);
    var f5 = 0, f2 = 0; D.queries.forEach(function (q) { f5 += q[1]; f2 += q[2]; });
    $('found').textContent = n(f2) + ' уверенных';
    $('foundSub').textContent = 'всего кандидатов ' + n(f5) + ' · фамилий ' + D.queries.length;
    $('lines').textContent = n(T.lines);
    $('linesSub').textContent = T.scan ? 'в среднем ' + n(T.lines / T.scan) + ' на кадр' : '—';

    $('queries').innerHTML = D.queries.map(function (q) {
      return '<tr><td>' + esc(cap(q[0])) + '</td><td class="r num">' + n(q[2]) + '</td><td class="r num">' + n(q[1]) + '</td><td class="r num">' + q[3] + '</td></tr>';
    }).join('') || '<tr><td colspan="4" class="muted">Пока ничего не просканировано</td></tr>';
    $('hits').innerHTML = D.hits.map(function (h) {
      return '<tr><td>' + esc(cap(h.q)) + (h.form && h.form !== h.q ? ' <span class="muted">«' + esc(h.form) + '»</span>' : '') + '<div class="sub">' + esc(h.title) + '</div></td><td class="r num">кадр ' + esc(String(h.frame).split('_').pop()) + '<div class="sub">' + (h.s >= D.thr2 ? '<span class="tag ok">уверенно</span>' : '<span class="tag">кандидат</span>') + '</div></td></tr>';
    }).join('') || '<tr><td class="muted">Находок пока нет</td></tr>';
    $('active').innerHTML = D.active.map(function (f) {
      return '<tr><td class="num">' + esc(f.dgs) + '</td><td class="title">' + esc(f.title) + '</td><td>' + tag(f.stage) + '</td><td class="num">' + prog(f) + '</td></tr>';
    }).join('') || '<tr><td colspan="4" class="muted">Сейчас ничего не сканируется</td></tr>';
    $('lastDone').innerHTML = D.last_done.map(function (f) {
      return '<tr><td class="title">' + esc(f.title) + '</td><td class="r num">' + n(f.f2) + ' / ' + n(f.f5) + '</td></tr>';
    }).join('') || '<tr><td class="muted">Готовых плёнок нет</td></tr>';
    films();

    var S = D.spark, svg = '';
    if (S.length > 1) {
      var t0 = S[0][0], t1 = S[S.length - 1][0], v0 = S[0][1], v1 = Math.max(S[S.length - 1][1], v0 + 1);
      var pts = S.map(function (p) { return ((p[0] - t0) / Math.max(1, t1 - t0) * 600).toFixed(1) + ',' + (86 - (p[1] - v0) / (v1 - v0) * 80).toFixed(1); });
      svg = '<polyline fill="none" stroke="#67c587" stroke-width="2" points="' + pts.join(' ') + '"/>';
      $('sparkNote').textContent = 'за ' + dur(t1 - t0) + ': +' + n(S[S.length - 1][1] - v0) + ' кадров';
    } else $('sparkNote').textContent = 'график появится через пару минут работы панели';
    $('spark').innerHTML = svg;
    $('foot').textContent = 'Порог «кандидат»: оценка ≥ ' + D.thr5.toFixed(2) + ' (5 % ложных), «уверенно»: ≥ ' + D.thr2.toFixed(2) + ' (2 % ложных). Источники прогонов: ' + D.runs.join('; ');
  }
  function tick() {
    if (!D) return;
    var age = Date.now() / 1000 - D.generated, dot = $('dot');
    dot.className = 'dot ' + (age < 120 ? 'live' : age < 600 ? 'stale' : 'dead');
    $('fresh').textContent = age < 120 ? 'данные свежие, ' + new Date(D.generated * 1000).toLocaleTimeString('ru-RU') : 'данные не обновлялись ' + dur(age) + ' — сборщик панели остановлен?';
  }
  var PNOTE = { max: 'Сканер работает без пауз.', half: 'После каждого кадра пауза той же длины: видеокарта занята примерно наполовину.', low: 'Видеокарта занята примерно на пятую часть: можно играть.', pause: 'Сканер стоит и продолжит с того же кадра. Модели остаются в видеопамяти; чтобы её освободить, сканер надо остановить.' };
  var canSet = location.protocol.indexOf('http') === 0 && location.port === '8768';
  function showPower(lv) {
    [].forEach.call($('power').children, function (b) { b.className = b.dataset.l === lv ? 'on' : ''; b.disabled = !canSet; });
    $('powerNote').textContent = canSet ? (PNOTE[lv] || '') : 'Сейчас: ' + (PNOTE[lv] || lv) + ' Чтобы переключать, откройте панель по адресу http://localhost:8768/';
  }
  function getPower() {
    if (!canSet) { if (D) showPower(D.power); return; }
    fetch('/power', { cache: 'no-store' }).then(function (r) { return r.json(); }).then(function (d) { showPower(d.level); }).catch(function () { $('powerNote').textContent = 'Сборщик панели не отвечает: регулятор недоступен.'; });
  }
  $('power').onclick = function (e) {
    var lv = e.target.dataset && e.target.dataset.l;
    if (!lv || !canSet) return;
    fetch('/power', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ level: lv }) }).then(function (r) { return r.json(); }).then(function (d) { showPower(d.level); }).catch(function () { $('powerNote').textContent = 'Не удалось переключить: сборщик панели не отвечает.'; });
  };
  getPower(); setInterval(getPower, 5000);
  $('filter').onchange = function () { if (D) films(); };
  pull(); setInterval(pull, 10000); setInterval(tick, 1000);
})();
</script>
</body></html>
"""


class Handler(SimpleHTTPRequestHandler):
    """Serves the panel folder on localhost and the power level: GET /power, POST /power {"level": ...}."""

    def log_message(self, *args):  # quiet
        pass

    def _json(self, code: int, obj: dict) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/power":
            return self._json(200, {"level": SP.level()})
        if path in ("/", "/index.html", "/scan.html"):
            self.path = "/panel.html"
        return super().do_GET()

    def do_POST(self):
        if self.path != "/power":
            return self._json(404, {"error": "not found"})
        try:
            lv = json.loads(self.rfile.read(min(200, int(self.headers.get("Content-Length") or 0)))).get("level")
            SP.set_level(lv)
        except (ValueError, AttributeError):
            return self._json(400, {"error": "level must be one of " + ", ".join(SP.LEVELS)})
        print(f"{time.strftime('%H:%M:%S')} power level -> {lv}", flush=True)
        return self._json(200, {"level": SP.level()})


def serve(root: Path, port: int) -> None:
    try:
        httpd = ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=str(root)))
    except OSError as e:
        print(f"panel server not started on port {port}: {e} (the page still works as a file, without the regulator)", flush=True)
        return
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    print(f"panel: http://localhost:{port}/", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=config.LIBRARY, help="library folder (default DEEPHOARD_LIBRARY); the panel is written there")
    ap.add_argument("--runs", type=Path, action="append", help="directory with scan runs (repeatable)")
    ap.add_argument("--interval", type=float, default=30)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--port", type=int, default=8768, help="localhost port of the panel with the power regulator (0 = no server)")
    a = ap.parse_args()
    roots = a.runs or DEFAULT_RUNS
    a.root.mkdir(parents=True, exist_ok=True)
    (a.root / "panel.html").write_text(HTML, encoding="utf-8")
    (a.root / "scan.html").write_text('<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0; url=panel.html"><a href="panel.html">DeepHoard — панель</a>\n', encoding="utf-8")
    state: dict = {}
    if a.port and not a.once:
        serve(a.root, a.port)
    while True:
        t = time.time()
        data = build(a.root, roots, state)
        tmp = a.root / "scan_live.js.tmp"
        tmp.write_text("window.DH_SCAN = " + json.dumps(data, ensure_ascii=False) + ";\n", encoding="utf-8")
        os.replace(tmp, a.root / "scan_live.js")
        T = data["tot"]
        print(f"{time.strftime('%H:%M:%S')} scan panel: {T['scan']}/{T['frames']} frames, {T['films_scan']}/{T['films']} films,"
              f" {time.time() - t:.1f} s", flush=True)
        if a.once:
            break
        time.sleep(max(5.0, a.interval - (time.time() - t)))


if __name__ == "__main__":
    main()
