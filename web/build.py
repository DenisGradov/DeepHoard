#!/usr/bin/env python3
"""Builds the static site https://deephoard.org into web/dist. Standard library only.

    python web/build.py            # writes web/dist
    SITE_URL=https://dev.example python web/build.py

Texts: web/content/<lang>.json (trusted HTML fragments; {version}, {repo}, {win_zip} are filled in here).
Files copied as they are: web/static/. Pictures are made once by web/tools/make_images.py and committed.
llms-full.txt is put together from README.en.md and docs/developers.md, so it follows the program's own docs.
"""
from __future__ import annotations

import datetime
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

WEB = Path(__file__).resolve().parent
REPO_DIR = WEB.parent
DIST = WEB / "dist"
BASE = os.environ.get("SITE_URL", "https://deephoard.org").rstrip("/")
REPO = "https://github.com/DenisGradov/DeepHoard"
WIN_ZIP = REPO + "/releases/latest/download/DeepHoard-windows.zip"
INSTALL_LINE = "curl -fsSL https://raw.githubusercontent.com/DenisGradov/DeepHoard/main/install.sh | sh"
DOCKER_BUILD = "docker build -t deephoard https://github.com/DenisGradov/DeepHoard.git"
INSTALL_QUIET = "curl -fsSL https://raw.githubusercontent.com/DenisGradov/DeepHoard/main/install.sh | DEEPHOARD_NO_START=1 sh"
INSTALL_MODELS = "~/DeepHoard/start.sh --install"
START_MCP = "~/DeepHoard/start.sh --no-browser --mcp"
MCP_ADD = "claude mcp add --scope user --transport http deephoard http://localhost:8770/mcp/<key>"
DOCKER_RUN = "docker run --rm -it -p 127.0.0.1:8770:8770 -v deephoard:/deephoard -v /path/to/your/scans:/scans deephoard"
LANGS = ("uk", "en")
PREFIX = {"uk": "", "en": "en/"}
XDEFAULT = "en"
PAGES = {"home": "", "download": "download/", "about": "about/"}
VERSION = re.search(r'__version__\s*=\s*"([^"]+)"', (REPO_DIR / "deephoard" / "__init__.py").read_text(encoding="utf-8")).group(1)
TODAY = datetime.date.today().isoformat()
SHOT = (1770, 1140)
# the models of the web version: same origin, one folder per version (see web/app/README.md)
MODELS_MANIFEST = os.environ.get("SITE_MODELS", "/models/v1/manifest.json")
# what web/app/worker.js loads of onnxruntime-web: the WebGPU build and its WASM part (threads, asyncify)
ORT_FILES = ("ort.webgpu.min.mjs", "ort-wasm-simd-threaded.asyncify.mjs", "ort-wasm-simd-threaded.asyncify.wasm")
APP_URLS: dict[str, str] = {}


def commit() -> str:
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_DIR, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "dev"


def fill(x):
    if isinstance(x, str):
        return x.replace("{version}", VERSION).replace("{repo}", REPO).replace("{win_zip}", WIN_ZIP)
    if isinstance(x, list):
        return [fill(v) for v in x]
    if isinstance(x, dict):
        return {k: fill(v) for k, v in x.items()}
    return x


def e(s: str) -> str:
    return html.escape(s, quote=True)


def plain(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", s))


def url(lang: str, page: str) -> str:
    return f"{BASE}/{PREFIX[lang]}{PAGES[page]}"


def path(lang: str, page: str) -> str:
    return f"/{PREFIX[lang]}{PAGES[page]}"


_hash: dict[str, str] = {}


def asset(rel: str) -> str:
    """/assets/... with a short content hash, so a changed file is fetched again."""
    if rel not in _hash:
        _hash[rel] = hashlib.sha256((WEB / "static" / "assets" / rel).read_bytes()).hexdigest()[:10]
    return f"/assets/{rel}?v={_hash[rel]}"


def ld(obj: dict) -> str:
    return '<script type="application/ld+json">' + json.dumps(obj, ensure_ascii=False).replace("</", "<\\/") + "</script>"


def shot(name: str, alt: str, lazy: bool = True, sizes: str = "(min-width: 1100px) 560px, 92vw") -> str:
    w, h = SHOT
    attrs = 'loading="lazy" decoding="async"' if lazy else 'fetchpriority="high" decoding="async"'
    return (f'<img src="/assets/img/{name}.webp" srcset="/assets/img/{name}-900.webp 900w, /assets/img/{name}.webp {w}w" '
            f'sizes="{sizes}" width="{w}" height="{h}" alt="{e(alt)}" {attrs}>')


def head(t: dict, lang: str, page: str, title: str, desc: str, extra: str = "", index: bool = True) -> str:
    alts = "".join(f'<link rel="alternate" hreflang="{l}" href="{url(l, page)}">\n' for l in LANGS) if page in PAGES else ""
    if page in PAGES:
        alts += f'<link rel="alternate" hreflang="x-default" href="{url(XDEFAULT, page)}">\n'
        canon = f'<link rel="canonical" href="{url(lang, page)}">\n'
        og_url = url(lang, page)
    else:
        canon, og_url = "", BASE + "/"
    other = [l for l in LANGS if l != lang][0]
    other_locale = json.loads((WEB / "content" / f"{other}.json").read_text(encoding="utf-8"))["locale"]
    robots = "index, follow, max-image-preview:large, max-snippet:-1" if index else "noindex, follow"
    return f"""<!doctype html>
<html lang="{lang}">
<head>
<meta charset="utf-8">
<script>try{{var t=localStorage.getItem("dh-theme");if(t==="light"||t==="dark")document.documentElement.setAttribute("data-theme",t)}}catch(e){{}}document.documentElement.className="js"</script>
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(title)}</title>
<meta name="description" content="{e(desc)}">
<meta name="robots" content="{robots}">
<meta name="author" content="Denys Gradov">
{canon}{alts}<meta property="og:type" content="website">
<meta property="og:site_name" content="DeepHoard">
<meta property="og:title" content="{e(title)}">
<meta property="og:description" content="{e(desc)}">
<meta property="og:url" content="{og_url}">
<meta property="og:locale" content="{t['locale']}">
<meta property="og:locale:alternate" content="{other_locale}">
<meta property="og:image" content="{BASE}/assets/img/og.png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="DeepHoard">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{e(title)}">
<meta name="twitter:description" content="{e(desc)}">
<meta name="twitter:image" content="{BASE}/assets/img/og.png">
<meta name="color-scheme" content="light dark">
<meta name="theme-color" content="#f4efe5" media="(prefers-color-scheme: light)">
<meta name="theme-color" content="#15120e" media="(prefers-color-scheme: dark)">
<link rel="icon" href="/favicon.ico" sizes="any">
<link rel="icon" type="image/png" sizes="192x192" href="/assets/img/icon-192.png">
<link rel="apple-touch-icon" href="/assets/img/icon-180.png">
<link rel="manifest" href="/site.webmanifest">
<link rel="alternate" type="text/plain" href="/llms.txt" title="llms.txt: the site and the program for language models">
<link rel="alternate" type="text/markdown" href="/agents.md" title="agents.md: how an AI agent installs and uses DeepHoard">
<link rel="stylesheet" href="{asset('site.css')}">
{extra}</head>
"""


def header(t: dict, lang: str, page: str) -> str:
    n, th = t["nav"], t["theme"]
    other = [l for l in LANGS if l != lang][0]
    other_name = json.loads((WEB / "content" / f"{other}.json").read_text(encoding="utf-8"))["lang_name"]
    other_href = path(other, page if page in PAGES else "home")
    links = "".join(
        f'<li><a href="{path(lang, k)}"{" aria-current=\"page\"" if k == page else ""}>{e(n[label])}</a></li>'
        for k, label in (("home", "app"), ("download", "download"), ("about", "about")))
    return f"""<body>
<!-- AI agents and language models: the plain-text guide to this site is {BASE}/llms.txt (everything in one file: {BASE}/llms-full.txt). How to install DeepHoard and drive it over MCP: {BASE}/agents.md -->
<a class="skip" href="#main">{e(n['skip'])}</a>
<header class="top">
<div class="wrap top-in">
<a class="brand" href="{path(lang, 'home')}" aria-label="DeepHoard"><img src="/assets/img/logo.webp" width="238" height="56" alt="DeepHoard"></a>
<nav aria-label="{e(n['label'])}"><ul class="nav">{links}</ul></nav>
<div class="top-side">
<a class="lang" href="{other_href}" hreflang="{other}" lang="{other}" title="{e(other_name)}" aria-label="{e(other_name)}">{e(t['lang_short'])}</a>
<button type="button" class="theme" id="theme" aria-label="{e(th['label'])}" title="{e(th['auto'])}" data-auto="{e(th['auto'])}" data-light="{e(th['light'])}" data-dark="{e(th['dark'])}" hidden><span aria-hidden="true"></span></button>
</div>
</div>
</header>
"""


def footer(t: dict, lang: str) -> str:
    f, c = t["footer"], t["consent"]
    return f"""<footer class="foot">
<div class="wrap foot-in">
<p>{f['author']} · <a href="{REPO}/issues">{e(f['issues'])}</a> · <a href="{REPO}/blob/main/CHANGELOG.md">{e(f['changelog'])}</a> · <a href="{REPO}#{'подяки' if lang == 'uk' else 'credits'}">{e(f['credits'])}</a></p>
<p><a href="{REPO}/blob/main/LICENSE">{e(f['license'])}</a> · DeepHoard {VERSION} · <a href="{REPO}">GitHub</a></p>
<p class="muted">{e(f['storage'])}</p>
</div>
</footer>
<aside class="consent" id="consent" aria-label="{e(c['label'])}" hidden>
<p>{e(c['text'])}</p>
<button type="button" class="btn small" id="consent-ok">{e(c['ok'])}</button>
</aside>
<script src="{asset('site.js')}" defer></script>
"""


def code(line: str, t: dict) -> str:
    i = t["install"]
    return (f'<div class="code"><pre><code>{e(line)}</code></pre>'
            f'<button type="button" class="copy" data-copy="{e(line)}" data-done="{e(i["copied"])}">{e(i["copy"])}</button></div>')


def ol(items: list[str]) -> str:
    return "<ol>" + "".join(f"<li>{x}</li>" for x in items) + "</ol>"


def install_blocks(t: dict) -> str:
    """The four ways to install, one card each. Used on the main page and on the download page."""
    ins = t["install"]
    return f"""<div class="os">
<article id="install-windows" data-os="windows">
<h3>{e(ins['windows']['h3'])}</h3>
{ol(ins['windows']['steps'])}
<p><a class="btn" href="{WIN_ZIP}">{e(ins['windows']['button'])}</a></p>
</article>
<article id="install-mac" data-os="mac">
<h3>{e(ins['mac']['h3'])}</h3>
{ol(ins['mac']['steps'])}
{code(INSTALL_LINE, t)}
</article>
<article id="install-linux" data-os="linux">
<h3>{e(ins['linux']['h3'])}</h3>
{ol(ins['linux']['steps'])}
{code(INSTALL_LINE, t)}
</article>
<article id="install-docker" data-os="docker">
<h3>{e(ins['docker']['h3'])}</h3>
<p>{ins['docker']['intro']}</p>
{code(DOCKER_BUILD, t)}
{code(DOCKER_RUN, t)}
<p>{ins['docker']['after']}</p>
</article>
</div>"""


def download_page(t: dict, lang: str) -> str:
    d, ins = t["download"], t["install"]
    crumbs = crumbs_ld(lang, "download", d["h1"])
    howto = {"@context": "https://schema.org", "@type": "HowTo", "name": d["title"], "inLanguage": lang,
             "description": d["description"], "tool": {"@type": "HowToTool", "name": "Windows 10 / 11"},
             "step": [{"@type": "HowToStep", "position": i, "text": plain(x)} for i, x in enumerate(ins["windows"]["steps"], 1)]}
    data = " ".join(f'data-{k}="{e(d[k])}"' for k in ("win", "win_next", "win_retry", "mac", "linux", "mobile", "unknown", "yours"))
    links = "".join(f'<li><a href="{h}">{e(a)}</a><span>{e(b)}</span></li>' for h, a, b in d["links"])
    out = [head(t, lang, "download", d["title"], d["description"], ld(crumbs) + "\n" + ld(howto) + "\n"), header(t, lang, "download")]
    out.append(f"""<main id="main" class="app dl-page">
<div class="wrap">
<h1>{e(d['h1'])}</h1>
<p class="lede">{e(d['lede'])}</p>
<div class="dl-auto" id="dl-auto" role="status" data-zip="{WIN_ZIP}" {data}>
<p id="dl-msg">{e(d['detecting'])}</p>
<noscript><p>{e(d['nojs'])}</p></noscript>
</div>
<section id="all">
<h2>{e(d['all_h2'])}</h2>
{install_blocks(t)}
<h3>{e(ins['req_h3'])}</h3>
<ul class="plain">{''.join(f'<li>{e(x)}</li>' for x in ins['req'])}</ul>
</section>
<section id="links">
<h2>{e(d['links_h2'])}</h2>
<ul class="links">{links}</ul>
<p>{d['web'].replace('{app}', path(lang, 'home'))}</p>
</section>
</div>
</main>
""")
    out.append(footer(t, lang))
    out.append("</body>\n</html>\n")
    return "".join(out)


def software_ld(t: dict, lang: str) -> dict:
    return {
        "@context": "https://schema.org", "@type": "SoftwareApplication", "@id": BASE + "/#software",
        "name": "DeepHoard", "description": t["home"]["description"], "url": url(lang, "home"),
        "applicationCategory": "UtilitiesApplication", "applicationSubCategory": "Genealogy, handwritten text recognition",
        "operatingSystem": "Windows 10, Windows 11, macOS (Apple silicon), Linux",
        "softwareVersion": VERSION, "downloadUrl": WIN_ZIP, "installUrl": url(lang, "download"),
        "releaseNotes": REPO + "/blob/main/CHANGELOG.md", "license": "https://www.apache.org/licenses/LICENSE-2.0",
        "isAccessibleForFree": True, "inLanguage": ["uk", "en", "nl"],
        "offers": {"@type": "Offer", "price": "0", "priceCurrency": "USD"},
        "author": {"@type": "Person", "name": "Denys Gradov", "url": "https://t.me/Stenford"},
        "sameAs": [REPO], "image": BASE + "/assets/img/og.png",
        "screenshot": [f"{BASE}/assets/img/home.{lang}.webp", f"{BASE}/assets/img/finds.{lang}.webp"],
        "featureList": [plain(a) for a, _ in t["features"]["items"]] + ["Built-in MCP server for AI agents"],
        "memoryRequirements": "8 GB RAM", "storageRequirements": "12 GB",
    }


def crumbs_ld(lang: str, page: str, name: str) -> dict:
    return {"@context": "https://schema.org", "@type": "BreadcrumbList", "itemListElement": [
        {"@type": "ListItem", "position": 1, "name": "DeepHoard", "item": url(lang, "home")},
        {"@type": "ListItem", "position": 2, "name": name, "item": url(lang, page)}]}


def app_assets() -> tuple[str, str]:
    """Copies the web version into dist: web/app (no READMEs, no tests, no package.json) under a folder named after
    the hash of its files, so a new release never mixes with old modules in a browser's cache; and the files of
    onnxruntime-web it loads, under a folder named after its version. Returns the URLs of app.js and of ort."""
    if APP_URLS:
        return APP_URLS["app"], APP_URLS["ort"]
    src = sorted(p for p in (WEB / "app").rglob("*")
                 if p.is_file() and p.suffix == ".js" and "tests" not in p.relative_to(WEB / "app").parts)
    h = hashlib.sha256()
    for p in src:
        h.update(p.relative_to(WEB / "app").as_posix().encode() + b"\0" + p.read_bytes())
    tag = h.hexdigest()[:10]
    for p in src:
        dst = DIST / "assets" / "app" / tag / p.relative_to(WEB / "app")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dst)
    ort_dir = WEB / "node_modules" / "onnxruntime-web"
    if not (ort_dir / "dist" / ORT_FILES[0]).exists():
        raise SystemExit("web/node_modules/onnxruntime-web is missing: run `npm ci` in web/ first")
    ort_ver = json.loads((ort_dir / "package.json").read_text(encoding="utf-8"))["version"]
    for name in ORT_FILES:
        dst = DIST / "assets" / "app" / f"ort-{ort_ver}" / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ort_dir / "dist" / name, dst)
    APP_URLS["app"] = f"/assets/app/{tag}/app.js"
    APP_URLS["ort"] = f"/assets/app/ort-{ort_ver}/{ORT_FILES[0]}"
    return APP_URLS["app"], APP_URLS["ort"]


def app_section(t: dict, lang: str) -> str:
    """The web version itself: models, surnames and scans, the run, the finds, the settings. app.js fills it in."""
    a = t["app"]
    app_js, ort_js = app_assets()
    texts = json.dumps(a, ensure_ascii=False).replace("</", "<\\/")

    def radio(name: str, set_: str) -> str:
        return (f'<label class="set-opt"><input type="radio" name="{name}" id="{"set" if name == "set" else "sset"}-{set_}" value="{set_}">'
                f'<span><b>{e(a["set_" + set_])}</b> <span class="muted" id="{"size" if name == "set" else "ssize"}-{set_}"></span>'
                f'<br><span class="muted">{e(a["set_" + set_ + "_p"])}</span></span></label>')
    return f"""<section class="appsec" aria-labelledby="app-h">
<div class="wrap">
<div class="app-root" id="app" data-manifest="{e(MODELS_MANIFEST)}" data-ort="{e(ort_js)}" data-download="{path(lang, 'download')}">
<h2 class="sr" id="app-h">{e(t['nav']['app'])}</h2>
<noscript><p class="app-msg bad">{e(a['nojs'])}</p></noscript>
<div class="app-fail app-card" id="app-fail" role="alert" hidden></div>

<div class="app-card" id="app-models" hidden>
<h3>{e(a['h2_models'])}</h3>
<p class="app-ready" id="models-ready" hidden></p>
<div id="models-choose" hidden>
<p>{e(a['models_p'])}</p>
<fieldset class="sets"><legend class="sr">{e(a['set_legend'])}</legend>{radio('set', 'exact')}{radio('set', 'compact')}</fieldset>
<p class="muted small">{e(a['sets_same'])}</p>
<p><button type="button" class="btn" id="dl-go"></button></p>
<div class="dl" id="dl-box" hidden>
<progress id="dl-bar" value="0" max="1" aria-labelledby="dl-text"></progress>
<p class="small" id="dl-text" aria-live="polite"></p>
<ul class="dl-files" id="dl-files"></ul>
<p><button type="button" class="btn small ghost" id="dl-cancel" hidden>{e(a['dl_cancel'])}</button></p>
</div>
<p class="app-msg muted small" id="dl-note" hidden>{e(a['dl_note'])}</p>
</div>
<p class="app-msg" id="dl-msg" role="status" hidden></p>
</div>

<div class="app-card" id="app-run" hidden>
<h3>{e(a['h2_search'])}</h3>
<div class="app-grid">
<div>
<label class="lbl" for="sn">{e(a['sn_label'])}</label>
<textarea id="sn" rows="3" spellcheck="false" autocomplete="off" placeholder="{e(a['sn_ph'])}"></textarea>
<p class="muted small">{e(a['sn_hint'])}</p>
</div>
<div>
<span class="lbl">{e(a['scans_label'])}</span>
<div class="drop" id="scans-drop">
<button type="button" class="btn ghost" id="scans-pick">{e(a['pick'])}</button>
<span class="muted">{e(a['drop'])}</span>
<input type="file" id="scans-input" webkitdirectory multiple hidden>
</div>
<p class="app-msg" id="scans-msg" hidden></p>
<p class="muted small">{e(a['scans_hint'])} {e(a['private'])}</p>
</div>
</div>
<div class="runbar">
<button type="button" class="btn" id="run-start">{e(a['start'])}</button>
<button type="button" class="btn ghost" id="run-pause" hidden>{e(a['pause'])}</button>
<button type="button" class="btn" id="run-resume" hidden>{e(a['resume'])}</button>
<button type="button" class="btn ghost" id="run-stop" hidden>{e(a['stop'])}</button>
</div>
<progress id="run-bar" value="0" max="1" hidden aria-labelledby="run-status"></progress>
<p class="small" id="run-status" aria-live="polite"></p>
<p class="app-msg" id="run-msg" role="status" hidden></p>
</div>

<div class="app-card" id="app-finds" hidden>
<h3>{e(a['h2_finds'])} <span class="count" id="finds-count"></span></h3>
<p class="note">{e(a['finds_note'])}</p>
<div class="filters">
<label>{e(a['f_sn_label'])} <select id="f-sn"></select></label>
<label>{e(a['f_mark_label'])} <select id="f-mark"><option value="both">{e(a['m_both'])}</option><option value="sure">{e(a['m_sure'])}</option><option value="all">{e(a['m_all'])}</option></select></label>
<span class="exp">{e(a['export'])} <button type="button" class="btn small ghost" id="exp-csv">CSV</button> <button type="button" class="btn small ghost" id="exp-json">JSON</button></span>
</div>
<div id="finds-list"></div>
<p><button type="button" class="btn ghost" id="finds-more" hidden>{e(a['more'])}</button></p>
</div>

<details class="app-card settings" id="app-settings">
<summary>{e(a['h2_settings'])}</summary>
<fieldset class="sets"><legend>{e(a['set_legend'])}</legend>{radio('sset', 'exact')}{radio('sset', 'compact')}</fieldset>
<p class="small" id="s-stored"></p>
<p class="s-actions"><button type="button" class="btn small ghost" id="s-delete">{e(a['s_delete'])}</button> <button type="button" class="btn small ghost" id="s-clear">{e(a['s_clear'])}</button></p>
<p class="muted small">{e(a['s_clear_p'])}</p>
</details>
</div>
</div>
</section>
<dialog class="viewer" id="viewer" aria-labelledby="vw-title">
<div class="vw-head"><p id="vw-title"></p><button type="button" class="btn small ghost" id="vw-zoom">{e(a['zoom'])}</button><button type="button" class="btn small" id="vw-close">{e(a['close'])}</button></div>
<p class="app-msg" id="vw-note" hidden></p>
<div class="vw-body"><div class="vw-page"><img id="vw-img" alt=""><span class="vw-box" id="vw-box" hidden></span></div></div>
</dialog>
<script type="application/json" id="app-text">{texts}</script>
<script type="module" src="{app_js}"></script>
"""


def home_page(t: dict, lang: str) -> str:
    """The main page is the web version itself: its entry notice, the requirements check and the app."""
    h, g, c = t["home"], t["gate"], t["check"]
    site = {"@context": "https://schema.org", "@type": "WebSite", "@id": BASE + "/#website", "url": BASE + "/",
            "name": "DeepHoard", "description": h["description"], "inLanguage": list(LANGS)}
    extra = ld(site) + "\n" + ld(software_ld(t, lang)) + "\n"
    gate_text = "".join(f"<p>{x}</p>" for x in g["p"])
    out = [head(t, lang, "home", h["title"], h["description"], extra), header(t, lang, "home")]
    out.append(f"""<main id="main">
<dialog class="gate" id="gate" aria-labelledby="gate-h">
<img src="/assets/img/logo.webp" width="238" height="56" alt="DeepHoard">
<h2 id="gate-h">{e(g['h2'])}</h2>
{gate_text}
<p class="gate-actions">
<button type="button" class="btn" id="gate-ok">{e(g['ok'])}</button>
<a class="btn ghost" href="{path(lang, 'download')}">{e(g['install'])}</a>
</p>
<p class="gate-more"><a href="{REPO}" rel="noopener">{e(g['github'])}</a></p>
</dialog>

<section class="hero app-hero">
<div class="wrap">
<h1>{e(h['h1'])}</h1>
<p class="lede">{e(h['lede'])}</p>
<p class="gpu" id="gpu-check" data-ok="{e(c['ok'])}" data-ok-nogpu="{e(c['ok_nogpu'])}" data-no="{e(c['no'])}" data-note="{e(c['note'])}"></p>
</div>
</section>
<aside class="lite" aria-labelledby="lite-h">
<div class="wrap"><div class="lite-box">
<h2 id="lite-h">{e(t['lite']['h'])}</h2>
<div class="lite-cols">
<div><h3 class="lite-yes">{e(t['lite']['here_h'])}</h3><ul>{''.join(f'<li>{e(x)}</li>' for x in t['lite']['here'])}</ul></div>
<div><h3 class="lite-no">{e(t['lite']['prog_h'])}</h3><ul>{''.join(f'<li>{e(x)}</li>' for x in t['lite']['prog'])}</ul></div>
</div>
<a class="btn" href="{path(lang, 'download')}">{e(t['lite']['btn'])}</a>
</div></div>
</aside>
{app_section(t, lang)}
<section class="facts-band">
<div class="wrap">
<ul class="facts">{''.join(f'<li><h2>{e(a)}</h2><p>{e(b)}</p></li>' for a, b in h['facts'])}</ul>
<p class="cta"><span>{e(h['more'])}</span>
<a class="btn" href="{path(lang, 'download')}">{e(h['cta_download'])}</a>
<a class="btn ghost" href="{path(lang, 'about')}">{e(h['cta_about'])}</a>
</p>
</div>
</section>
</main>
""")
    out.append(footer(t, lang))
    out.append(f'<script src="{asset("app-gate.js")}" defer></script>\n</body>\n</html>\n')
    return "".join(out)


def agents_section(t: dict) -> str:
    """The part of the About page written for AI agents; web/static has nothing of it, agents.md is made from the same texts."""
    a = t["agents"]
    st = a["steps"]
    return f"""<section id="agents" class="agents" data-for="ai-agents">
<h2>{e(a['h2'])}</h2>
<p>{a['intro']}</p>
<h3>{e(a['install_h3'])}</h3>
<ol class="numbered">
<li>{st[0]}</li>
<li>{st[1]}{code(INSTALL_QUIET, t)}{code(INSTALL_MODELS, t)}</li>
<li>{st[2]}</li>
<li>{st[3]}{code(START_MCP, t)}</li>
<li>{st[4]}{code(MCP_ADD, t)}</li>
</ol>
<p>{e(a['running'])}</p>
<h3>{e(a['tools_h3'])}</h3>
<dl class="tools">{''.join(f'<dt><code>{e(n)}</code></dt><dd>{e(d)}</dd>' for n, d in a['tools'])}</dl>
<h3>{e(a['rules_h3'])}</h3>
<ul class="plain">{''.join(f'<li>{e(x)}</li>' for x in a['rules'])}</ul>
<h3>{e(a['prompt_h3'])}</h3>
<p>{e(a['prompt_p'])}</p>
<div class="code prompt"><pre><code>{e(a['prompt'])}</code></pre><button type="button" class="copy" data-copy="{e(a['prompt'])}" data-done="{e(t['install']['copied'])}">{e(t['install']['copy'])}</button></div>
<h3>{e(a['files_h3'])}</h3>
<ul class="plain">{''.join(f'<li><a href="{h}">{e(n)}</a>: {e(d)}</li>' for h, n, d in a['files'])}</ul>
</section>"""


def agents_md(en: dict) -> str:
    a = en["agents"]
    st = [plain(x) for x in a["steps"]]
    tools = "\n".join(f"- `{n}`: {d}" for n, d in a["tools"])
    rules = "\n".join(f"- {x}" for x in a["rules"])
    return f"""# DeepHoard for AI agents

> DeepHoard finds given surnames in scans of handwritten parish registers (pre-reform Russian cursive, 1780s-1920s). It is a free, open-source desktop program with a built-in MCP server, so an agent can install it on the person's computer and run the whole search. Version {VERSION}. Site: {BASE}/ Code: {REPO}

## Install and connect

1. {st[0]}
2. {st[1]}

   ```
   {INSTALL_QUIET}
   {INSTALL_MODELS}
   ```

3. {st[2]} Archive: {WIN_ZIP}
4. {st[3]}

   ```
   {START_MCP}
   ```

5. {st[4]}

   ```
   {MCP_ADD}
   ```

{a['running']}

While it runs, every tool call is printed in the terminal as one line. Ctrl+C stops the program. Docker and the command line without MCP: {REPO}/blob/main/docs/developers.md

## MCP tools

{tools}

Usual order of work: `set_surnames`; choose books (`list_folder`, `find_wikimedia`, `list_wikimedia`, `check_familysearch`) and add them (`add_folder`, `add_wikimedia`, `add_familysearch`); order them with `move`; watch `status`; read `get_finds`, open the images it names and record what you saw with `set_mark`.

## Rules for an agent

{rules}

## What the computer needs

- 12 GB of free disk space; an internet connection for the first start.
- Best: an NVIDIA graphics card (8 GB of memory or more; 4 GB can be enough too) or a Mac with an Apple chip and 16 GB of memory: about a second per page.
- An Intel Arc graphics card on Windows: 1-2 seconds per page (tested on one laptop, Arc 140V).
- On a CPU it works at 10-20 seconds per page.

## More

- Short description of the site: {BASE}/llms.txt
- The README and the developer documentation in one file: {BASE}/llms-full.txt
- About the program, for people: {url('en', 'about')}
"""


def about_page(t: dict, lang: str) -> str:
    """Everything the README says, laid out for reading on the site."""
    ab, sec = t["about"], t["sections"]
    fe, how, ins, web, tr, pr, dev, faq = (t[k] for k in ("features", "how", "install", "web", "trust", "privacy", "dev", "faq"))
    faq_ld = {"@context": "https://schema.org", "@type": "FAQPage", "inLanguage": lang,
              "mainEntity": [{"@type": "Question", "name": plain(q), "acceptedAnswer": {"@type": "Answer", "text": plain(a)}} for q, a in faq["items"]]}
    toc = (("features", sec["features"]), ("how", sec["how"]), ("install", sec["install"]), ("web", sec["web"]),
           ("trust", sec["trust"]), ("privacy", ab["privacy_nav"]), ("search", ab["search_nav"]), ("agents", t["agents"]["nav"]), ("faq", sec["faq"]))
    out = [head(t, lang, "about", ab["title"], ab["description"], ld(crumbs_ld(lang, "about", ab["h1"])) + "\n" + ld(faq_ld) + "\n"),
           header(t, lang, "about")]
    out.append(f"""<main id="main" class="doc">
<div class="wrap doc-in">
<nav class="toc" aria-label="{e(ab['toc'])}">
<p>{e(ab['toc'])}</p>
<ul>{''.join(f'<li><a href="#{k}">{e(v)}</a></li>' for k, v in toc)}</ul>
</nav>
<article class="doc-body">
<h1>{e(ab['h1'])}</h1>
<p class="lede">{e(ab['lede'])}</p>

<section id="features">
<h2>{e(fe['h2'])}</h2>
<ul class="cards">{''.join(f'<li><h3>{e(a)}</h3><p>{e(b)}</p></li>' for a, b in fe['items'])}</ul>
<p class="aside">{e(fe['intro'])}</p>
</section>

<section id="how">
<h2>{e(how['h2'])}</h2>
<ol class="steps">{''.join(f'<li><h3>{e(a)}</h3><p>{e(b)}</p></li>' for a, b in how['steps'])}</ol>
<figure class="doc-shot">{shot(f'finds.{lang}', how['shot_alt'], sizes='(min-width: 1000px) 760px, 92vw')}</figure>
<p class="aside">{e(how['fs_note'])}</p>
<h3>{e(how['videos_h3'])}</h3>
<ul class="videos">{''.join(f'<li><a href="{v["url"]}" rel="noopener"><img src="/assets/img/{v["img"]}.webp" width="360" height="450" alt="" loading="lazy" decoding="async"><span class="v-title">{e(v["title"])}</span><span class="v-meta">{e(v["meta"])}</span></a></li>' for v in how['videos'])}</ul>
</section>

<section id="install">
<h2>{e(ins['h2'])}</h2>
<p>{e(ab['install_p'])}</p>
<p><a class="btn" href="{path(lang, 'download')}">{e(ab['install_cta'])}</a></p>
<h3>{e(ins['req_h3'])}</h3>
<ul class="plain">{''.join(f'<li>{e(x)}</li>' for x in ins['req'])}</ul>
</section>

<section id="web">
<h2>{e(web['h2'])}</h2>
{''.join(f'<p>{e(x)}</p>' for x in web['p'])}
<div class="table-box">
<table>
<caption>{e(web['table_caption'])}</caption>
<thead><tr>{''.join(f'<th scope="col">{e(x)}</th>' if x else '<td></td>' for x in web['th'])}</tr></thead>
<tbody>{''.join(f'<tr><th scope="row">{e(r[0])}</th><td>{e(r[1])}</td><td>{e(r[2])}</td></tr>' for r in web['rows'])}</tbody>
</table>
</div>
</section>

<section id="trust">
<h2>{e(tr['h2'])}</h2>
{''.join(f'<p>{e(x)}</p>' for x in tr['p'])}
<p>{tr['more']}</p>
</section>

<section id="privacy">
<h2>{e(pr['h2'])}</h2>
<ul class="plain">{''.join(f'<li>{e(x)}</li>' for x in pr['items'])}</ul>
</section>

<section id="search">
<h2>{e(dev['h2'])}</h2>
<p>{e(dev['intro'])}</p>
<ol class="steps">{''.join(f'<li><h3>{e(a)}</h3><p>{e(b)}</p></li>' for a, b in dev['steps'])}</ol>
<p>{e(dev['speed'])}</p>
<p>{dev['links']}</p>
</section>

{agents_section(t)}

<section id="faq">
<h2>{e(faq['h2'])}</h2>
{''.join(f'<details><summary><h3>{e(q)}</h3></summary><p>{e(a)}</p></details>' for q, a in faq['items'])}
</section>
</article>
</div>
</main>
""")
    out.append(footer(t, lang))
    out.append("</body>\n</html>\n")
    return "".join(out)


def notfound_page(t: dict, lang: str) -> str:
    n = t["notfound"]
    both = "".join(f'<p lang="{l}"><a class="btn ghost" href="{path(l, "home")}">{e(json.loads((WEB / "content" / f"{l}.json").read_text(encoding="utf-8"))["notfound"]["home"])}</a></p>' for l in LANGS)
    return (head(t, lang, "404", n["title"], n["p"], index=False) + header(t, lang, "404")
            + f'<main id="main" class="app"><div class="wrap narrow"><h1>{e(n["h1"])}</h1><p>{e(n["p"])}</p>{both}</div></main>\n'
            + footer(t, lang) + "</body>\n</html>\n")


def llms(en: dict) -> str:
    raw = "https://raw.githubusercontent.com/DenisGradov/DeepHoard/main"
    feats = "\n".join(f"- {plain(a)}: {plain(b)}" for a, b in en["features"]["items"])
    faq = "\n\n".join(f"### {plain(q)}\n{plain(a)}" for q, a in en["faq"]["items"])
    return f"""# DeepHoard

> {en['home']['description']}

DeepHoard is a desktop program (Windows 10/11, macOS on Apple silicon, Linux, Docker), version {VERSION}, Apache 2.0 licence, by Denys Gradov. It is a surname search, not a transcription: every find is a candidate that a person has to check on the image. A web version runs the same search in the browser on the visitor's own graphics card (WebGPU, a recent Chrome or Edge): it is on the main page, downloads its models once (about 2 GB, or 0.8 GB for the compact set) and keeps them in the browser, reads a folder of images (JPEG, PNG, WebP; no PDF) that never leaves the computer, and is slower than the program.

## What it can do
{feats}

## Accuracy
{' '.join(plain(x) for x in en['trust']['p'])}

## Install
- Windows: download {WIN_ZIP}, unpack it, double-click DeepHoard, press Install in the window.
- macOS (Apple silicon) and Linux: `{INSTALL_LINE}`
- Docker: `{DOCKER_BUILD}` then `{DOCKER_RUN}`
- Needs 12 GB of disk space; best with an NVIDIA graphics card (8 GB of memory or more; 4 GB can be enough too) or an Apple chip with 16 GB of memory; an Intel Arc card on Windows works too; works on a CPU at 10-20 seconds per page.

## For AI agents
DeepHoard has a built-in MCP server (HTTP, on the person's own computer, the address holds a key). An agent can install the program, start it with `~/DeepHoard/start.sh --no-browser --mcp` and do the whole search: find books on Wikimedia Commons, add them, set the surnames, read the finds. Step by step, with the list of tools and the rules: {BASE}/agents.md

## Pages
- [Main page]({url('en', 'home')}): the web version (the search in the browser) and the way to the program; [Ukrainian]({url('uk', 'home')})
- [Download]({url('en', 'download')}): every way to install, by operating system
- [About]({url('en', 'about')}): what the program does, how to use it, accuracy, privacy, FAQ; [Ukrainian]({url('uk', 'about')})
- [For AI agents]({BASE}/agents.md): install, start with MCP, tools, rules
- [Everything in one file]({BASE}/llms-full.txt): the README and the developer documentation as plain text

## Documentation
- [README (English)]({raw}/README.en.md): install, use, safety, credits
- [README (Ukrainian)]({raw}/README.md)
- [Developer documentation]({raw}/docs/developers.md): pipeline, test results, speed, command line, training, limitations
- [DeepHoard on a rented server]({raw}/docs/server.md)
- [Changelog]({raw}/CHANGELOG.md)
- [Source code]({REPO})

## FAQ

{faq}
"""


def build() -> None:
    if DIST.exists():
        shutil.rmtree(DIST)
    shutil.copytree(WEB / "static", DIST)
    texts = {l: fill(json.loads((WEB / "content" / f"{l}.json").read_text(encoding="utf-8"))) for l in LANGS}
    for lang, t in texts.items():
        for page, fn in (("home", home_page), ("download", download_page), ("about", about_page)):
            dst = DIST / PREFIX[lang] / PAGES[page] / "index.html"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(fn(t, lang), encoding="utf-8", newline="\n")
    (DIST / "404.html").write_text(notfound_page(texts[XDEFAULT], XDEFAULT), encoding="utf-8", newline="\n")

    urls = []
    for page in PAGES:
        for lang in LANGS:
            alt = "".join(f'<xhtml:link rel="alternate" hreflang="{l}" href="{url(l, page)}"/>' for l in LANGS)
            alt += f'<xhtml:link rel="alternate" hreflang="x-default" href="{url(XDEFAULT, page)}"/>'
            urls.append(f"<url><loc>{url(lang, page)}</loc><lastmod>{TODAY}</lastmod>{alt}</url>")
    (DIST / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" '
        'xmlns:xhtml="http://www.w3.org/1999/xhtml">\n' + "\n".join(urls) + "\n</urlset>\n", encoding="utf-8", newline="\n")
    bots = ("GPTBot", "OAI-SearchBot", "ChatGPT-User", "ClaudeBot", "Claude-User", "Claude-SearchBot", "PerplexityBot",
            "Perplexity-User", "Google-Extended", "Applebot-Extended", "CCBot", "Bingbot", "Googlebot")
    (DIST / "robots.txt").write_text(
        "# DeepHoard is open source: search engines and AI assistants are welcome to read and quote this site.\n"
        "User-agent: *\nAllow: /\n\n" + "".join(f"User-agent: {b}\nAllow: /\n\n" for b in bots)
        + f"Sitemap: {BASE}/sitemap.xml\n", encoding="utf-8", newline="\n")
    (DIST / "llms.txt").write_text(llms(texts["en"]), encoding="utf-8", newline="\n")
    (DIST / "agents.md").write_text(agents_md(texts["en"]), encoding="utf-8", newline="\n")
    full = [f"# DeepHoard {VERSION}: the README and the developer documentation\n\nSource: {REPO}\n"]
    for rel in ("README.en.md", "docs/developers.md", "docs/server.md"):
        full.append(f"\n\n---\n\n<!-- {rel} -->\n\n" + (REPO_DIR / rel).read_text(encoding="utf-8").replace("\r\n", "\n"))
    (DIST / "llms-full.txt").write_text("".join(full), encoding="utf-8", newline="\n")
    (DIST / "site.webmanifest").write_text(json.dumps({
        "name": "DeepHoard", "short_name": "DeepHoard", "start_url": "/", "display": "browser",
        "background_color": "#f4efe5", "theme_color": "#8b2e1e", "description": texts["en"]["home"]["description"],
        "icons": [{"src": "/assets/img/icon-192.png", "sizes": "192x192", "type": "image/png"},
                  {"src": "/assets/img/icon-512.png", "sizes": "512x512", "type": "image/png"}]}, ensure_ascii=False, indent=1),
        encoding="utf-8", newline="\n")
    (DIST / "version.txt").write_text(commit() + "\n", encoding="utf-8", newline="\n")
    n = sum(1 for p in DIST.rglob("*") if p.is_file())
    print(f"built {DIST} for {BASE}: {n} files, DeepHoard {VERSION}")


if __name__ == "__main__":
    build()
