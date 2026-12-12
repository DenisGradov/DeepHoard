# The site deephoard.org

Static pages, no framework. Built by `web/build.py` (Python standard library only) into `web/dist/`, deployed by
GitHub Actions ([site.yml](../.github/workflows/site.yml)) on a push to `main`.

```
python web/build.py                                  # build into web/dist
python -m http.server 8793 --directory web/dist      # look at it: http://localhost:8793/
python web/tools/make_images.py                      # only when a screenshot or the logo changed (needs Pillow)
```

## What is where

| Path | What |
|---|---|
| `content/uk.json`, `content/en.json` | Every text of the site. The two files say the same thing: change both. Ukrainian is at `/`, English at `/en/` |
| `build.py` | The pages: `/` is the web version (its entry notice, its state), `/download/` the program by operating system, `/about/` everything the README says, and 404. Also `sitemap.xml`, `robots.txt`, `llms.txt`, `llms-full.txt`, `agents.md` (the section for AI agents of the About page as plain text), the manifest, `version.txt` |
| `static/assets/site.css`, `site.js` | The look (the colours of the program, light and dark) and the script of every page: copy buttons, the theme switch, the notice about stored data, and on `/download/` the detection of the system (on Windows the archive starts downloading by itself, once per visit) |
| `static/assets/app-gate.js` | The entry notice of the web version (closes only by its buttons) and the WebGPU check |
| `static/assets/img/` | Pictures made by `tools/make_images.py` from `docs/*.png` and the logo; committed |

The version shown on the site is `__version__` of the program. `llms-full.txt` is put together from `README.en.md`,
`docs/developers.md` and `docs/server.md`, so the site follows the program's docs by itself.

## Rules
- No long dash in the texts, only the short one.
- The commands in the section for AI agents (`agents` in the content files, `INSTALL_QUIET`, `START_MCP`, `MCP_ADD` in
  `build.py`) and the list of MCP tools repeat `deephoard/app.py` (`MCP_TOOLS`): change them together.
- The site has no analytics, no advertising, no cookies of its own and no sign-in. It keeps three values in the
  browser's `localStorage`: `dh-consent` (the notice was read), `dh-web-gate` (the entry notice of the web version
  was read) and `dh-theme` (light or dark, when the visitor chose one). Reading the entry notice also sets `dh-consent`, so a
  visitor sees one notice, not two. Say so on the site if that changes.
- Every page has one `h1`, a canonical address, `hreflang` links to the other language and JSON-LD; the workflow
  checks the first and the last.
- The web version (the main page) does not search yet. Do not write on the site that it does until it does.

## Server

`85.192.41.132`, nginx on the host, config `/etc/nginx/conf.d/deephoard.conf`, files in `/var/www/deephoard/prod`,
deploy user `deephoard` (key only). The certificate of the origin is issued by certbot and renews by itself; DNS and
the outer HTTPS are Cloudflare's. The secrets the workflow needs are listed at the top of `site.yml`.
