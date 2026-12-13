# The site deephoard.org

Static pages, no framework. Built by `web/build.py` (Python standard library only) into `web/dist/`, deployed by
GitHub Actions ([site.yml](../.github/workflows/site.yml)) on a push to `main`.

```
cd web && npm ci && cd ..                            # once: onnxruntime-web (and playwright-core for the tests)
python web/build.py                                  # build into web/dist
python web/tools/serve.py --models <folder with v1/> # look at it: http://127.0.0.1:8794/ (with the headers the web version needs)
python web/tools/make_images.py                      # only when a screenshot or the logo changed (needs Pillow)
```

The model files are not in the repository: `--models` points at a folder that holds `v1/manifest.json` and the files
it lists. Without `--models` the site works, but the web version cannot download its models.

## What is where

| Path | What |
|---|---|
| `content/uk.json`, `content/en.json` | Every text of the site. The two files say the same thing: change both. Ukrainian is at `/`, English at `/en/` |
| `build.py` | The pages: `/` is the web version (its entry notice, the requirements check and the app itself), `/download/` the program by operating system, `/about/` everything the README says, and 404. Also `sitemap.xml`, `robots.txt`, `llms.txt`, `llms-full.txt`, `agents.md` (the section for AI agents of the About page as plain text), the manifest, `version.txt` |
| `static/assets/site.css`, `site.js` | The look (the colours of the program, light and dark) and the script of every page: copy buttons, the theme switch, the notice about stored data, and on `/download/` the detection of the system (on Windows the archive starts downloading by itself, once per visit) |
| `static/assets/app-gate.js` | The entry notice of the web version (closes only by its buttons) and the WebGPU check |
| `static/assets/img/` | Pictures made by `tools/make_images.py` from `docs/*.png` and the logo; committed |
| `app/` | The web version: the search engine and the page script ([app/README.md](app/README.md)). `build.py` copies its `.js` files to `dist/assets/app/<hash of the files>/` and the onnxruntime-web files it loads to `dist/assets/app/ort-<version>/` |
| `tools/serve.py` | Local preview: serves `dist/` with the cross-origin isolation headers and `/models/` from a folder, with HTTP Range |
| `tests/` | Parity tests of the engine (`seg/`, `read/`) and the end-to-end test of the app in Chrome (`app/`); they read scans and models from folders outside the repository |

The version shown on the site is `__version__` of the program. `llms-full.txt` is put together from `README.en.md`,
`docs/developers.md` and `docs/server.md`, so the site follows the program's docs by itself.

## Rules
- No long dash in the texts, only the short one.
- The commands in the section for AI agents (`agents` in the content files, `INSTALL_QUIET`, `START_MCP`, `MCP_ADD` in
  `build.py`) and the list of MCP tools repeat `deephoard/app.py` (`MCP_TOOLS`): change them together.
- The site has no analytics, no advertising, no cookies of its own and no sign-in. It keeps three values in the
  browser's `localStorage`: `dh-consent` (the notice was read), `dh-web-gate` (the entry notice of the web version
  was read) and `dh-theme` (light or dark, when the visitor chose one). Reading the entry notice also sets `dh-consent`, so a
  visitor sees one notice, not two. The web version keeps its model files in the browser (OPFS, or the Cache API) and
  the surnames, settings and finds in IndexedDB `deephoard-web`; nothing of it leaves the computer. Say so on the site if that changes.
- Every page has one `h1`, a canonical address, `hreflang` links to the other language and JSON-LD; the workflow
  checks the first and the last.
- The web version (the main page) searches. The site makes no accuracy or speed claims for it beyond "slower than
  the program". Measured on the read half's 26 reference frames with 10 surnames (260 pairs): with the program's own
  line boxes 1 pair crosses a threshold in either set (a colour JPEG: the browser decodes RGB, the program the JPEG's
  luma; given the program's own grayscale decode, none does); end to end, with the browser's line finder, 2 pairs
  (exact: 1 find lost, 1 gained) and 9 (compact: 3 lost, 6 gained) cross a threshold.

## Server

`85.192.41.132`, nginx on the host, config `/etc/nginx/conf.d/deephoard.conf`, files in `/var/www/deephoard/prod`,
deploy user `deephoard` (key only). The certificate of the origin is issued by certbot and renews by itself; DNS and
the outer HTTPS are Cloudflare's. The secrets the workflow needs are listed at the top of `site.yml`.

### What the web version needs from nginx

- On every answer of the site (at least `/`, `/en/` and `/assets/`): `Cross-Origin-Opener-Policy: same-origin` and
  `Cross-Origin-Embedder-Policy: require-corp` (`add_header ... always;` in the `server` block, repeated in any
  `location` that has its own `add_header`). Without them the page is not cross-origin isolated, the WASM threads are
  off, and the app says so and stops.
- MIME types: `.mjs` and `.js` as `text/javascript`, `.wasm` as `application/wasm` (also needed for streaming
  compilation), `.onnx` as `application/octet-stream`, `.json` as `application/json`.
- `/models/<version>/`: the files of `manifest.json` (outside `prod/`, which rsync `--delete` empties: an `alias`).
  Range requests on (nginx default for static files; a broken download goes on from where it stopped). No gzip for
  `.onnx`. A version folder never changes: `Cache-Control: public, max-age=31536000, immutable` for the model files;
  `manifest.json` `no-cache`. A new set of models goes into a new folder (`v2`) and `SITE_MODELS` / `MODELS_MANIFEST`
  in `build.py` points at it.
- `/assets/app/<hash>/` and `/assets/app/ort-<version>/` never change either: `max-age=31536000, immutable` is safe.
- Cloudflare: its free plan does not cache files over 512 MB, so the 1.2 GB encoder comes from the origin each time;
  that is fine (Range works through Cloudflare), but count the origin's traffic.
