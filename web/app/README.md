# The web version: the search engine in the browser

The same search as `deephoard/search.py` (the v3 part: no record binding, no profiles), in plain ES modules, run by
onnxruntime-web on the visitor's own graphics card (WebGPU; the small CTC reader on the WASM backend).
Measurements behind the design: the spike report of 2026-12-13 (not in the repository).

| Folder | What | Python it repeats |
|---|---|---|
| `seg/` | a frame -> panels (CLAHE, halves, width 1600) -> text-line boxes (RF-DETR) | `panels.py`, `segment_rfdetr.py`, `nafrec.seg_inference` |
| `read/` | panels + line boxes + surnames -> scored pages (CTC reader, keyword pass, e10, split words, logistic) | `search.py`, `v3core.py`, `ctc.py`, `forms.py`, `textnorm.py`, `engine.py` |
| `engine.js` | one image file -> `seg.panels` (browser JPEG at quality 82, as the program's panel files) -> `seg.lines` -> `reader.readFrame` -> the row of the frame + small crops of the found lines | `search.py` driven by `app.py` |
| `worker.js` | the module Web Worker the page talks to: model files (download, check, keep, delete) and `engine.js` | |
| `store.js`, `sha256.js` | model files in the browser: OPFS (else the Cache API), streamed SHA-256, resumable with HTTP Range | `fetch.py` (models) |
| `db.js` | IndexedDB `deephoard-web`: settings, one record per read frame, crops of the finds | `runs/<film>.jsonl`, `settings.json` |
| `app.js` | the page: requirements check, model set and download, folder of scans, surnames, run, finds, export, settings | `page.html` |

Rules:

- The data shapes are the Python ones: line boxes as in `boxes.jsonl`, per-frame results as in `runs/<film>.jsonl`.
  A result of the web version must be comparable with the program's line by line.
- No framework, no bundler. Libraries come from `web/package.json`; nothing is loaded from a CDN at run time.
- Scans and test fixtures never go into the repository. Tests read them from the folder in `DEEPHOARD_WEB_FIXTURES`.
- Every numeric step has a parity test against the Python code in `web/tests/`.

## The app (main page of the site)

`web/build.py` writes the markup of the app into `/` and `/en/` (texts: `"app"` in `web/content/*.json`, given to
`app.js` as `#app-text`), copies the `.js` files of this folder to `/assets/app/<hash>/` and `ort.webgpu.min.mjs` with
its `ort-wasm-simd-threaded.asyncify.{mjs,wasm}` to `/assets/app/ort-<version>/`. The `#app` element carries the
URLs the worker needs: `data-manifest` (`/models/v1/manifest.json`, env `SITE_MODELS` at build time) and `data-ort`.

- **Models.** `manifest.json` lists `files` (bytes, sha256), `common` and `sets.exact` / `sets.compact` (`seg`,
  `encoder`, `decoder`). Nothing is downloaded before the visitor presses the button that names the size. Then
  `navigator.storage.persist()`, a quota check (`estimate()`), and file by file into OPFS
  (`/deephoard-models/<version>/`), hashed while it streams; `<name>.sha256` is written only when the hash matches. A
  stopped or broken download goes on from the end of the part (Range; the part is hashed first). Sessions are made
  from `blob:` URLs of the stored files, so only the model being opened is read into memory. Switching the set
  downloads only the files the other set lacks; "Delete the models" removes `/deephoard-models` (and any Cache API copy).
- **Run.** One worker, one frame at a time: decode (`createImageBitmap`, EXIF orientation applied, no colour
  management) -> panels -> line boxes -> reader. The CTC pass of the next frame is not overlapped with the GPU work
  of this one (`ctcFrame` / `finishFrame` would allow it with a second worker and a second copy of the CTC reader;
  left out for now: correctness first). Pause and stop act between frames.
- **What is kept.** Per frame `{ fid, book, path, size, mtime, set, searched, row, geom, times }`, `fid` = folder
  name + path + size + mtime: picking the same folder again skips the frames already read for these surnames, and
  only the missing surnames are read on a frame read before. `row` is the program's `runs/<film>.jsonl` line. Crops
  (WebP, at most 1200 px wide) are kept only for pages at or above the "maybe" threshold.
- **Finds** are sorted by score; marks as in the program: sure >= `thresholds.t2`, maybe >= `t5`, weak below.
  The whole page opens from the file picked in this visit, or from the folder handle of `showDirectoryPicker` kept in
  IndexedDB (the browser asks again); a folder given through `<input webkitdirectory>` has to be picked again.
- **Export.** CSV: the finds as filtered on the page. JSON: every frame row (all scores) with the folder and file.

## Tests

```
set DEEPHOARD_WEB_FIXTURES=<folder with seg/ and read/>
set DEEPHOARD_WEB_MODELS_ROOT=<folder with v1/manifest.json>
set DEEPHOARD_WEB_SHOTS=<folder for the screenshots>          (outside the repository)
python web/build.py
node web/tests/app/run.mjs [--only exact|compact] [--headed]
```

`tests/app/run.mjs` starts `tools/serve.py`, drives the installed Chrome (headless, WebGPU) through the first visit,
the download of a set, a run over the `seg/frames` fixtures with three surnames (with a pause), the viewer, the
filters, both exports, a reload (no model fetched again, the finds stay), "clear everything", the compact set, a
375 px view and the dark theme. It compares the exported rows with the read half's reference rows, and runs the same
worker once more with the program's own line boxes: that separates the line finder's differences (not bit-exact,
about 95 % of the boxes at IoU >= 0.9) from the rest of the pipeline.
