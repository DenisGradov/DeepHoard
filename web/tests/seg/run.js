// Parity test of web/app/seg against the Python program (fixtures made by make_fixtures.py).
//
//   set DEEPHOARD_WEB_FIXTURES=<folder with seg/>      (real scans: never inside the repository)
//   set DEEPHOARD_WEB_MODELS=<folder with rfdetr_fp16.onnx / rfdetr_fp32.onnx>   (default: <fixtures>/models)
//   node web/tests/seg/run.js [--model rfdetr_fp16.onnx,rfdetr_fp32.onnx] [--only a.jpg,b.jpg] [--headed]
//
// 1. In Node: the JS post-processing (polygons.js) on the exact boolean masks torch made -> must equal the
//    Python boxes.
// 2. In Chrome (installed, headless, WebGPU), in a Worker, per fixture frame: panels from the frame against the
//    Python panels (pixel difference), and line boxes on (a) the Python JPEG panel, (b) the JS panel, (c) the JS
//    panel passed through the browser's JPEG at quality 82, each against segment_rfdetr.py's boxes on the JPEG.
// Prints a table per panel and writes the raw results to <fixtures>/seg/results_<model>.json.
const http = require('http');
const fs = require('fs');
const path = require('path');
const { pathToFileURL } = require('url');

const WEB = path.resolve(__dirname, '..', '..');
const FIX = path.join(process.env.DEEPHOARD_WEB_FIXTURES || (() => { throw new Error('set DEEPHOARD_WEB_FIXTURES'); })(), 'seg');
const MODELS = process.env.DEEPHOARD_WEB_MODELS || path.join(path.dirname(FIX), 'models');
const CHROME = process.env.CHROME || 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const argv = process.argv.slice(2);
const arg = (k, d) => { const i = argv.indexOf(k); return i >= 0 ? argv[i + 1] : d; };
const models = arg('--model', 'rfdetr_fp16.onnx').split(',');
const only = arg('--only', '');

const ROOTS = { '/app/': path.join(WEB, 'app'), '/tests/': path.join(WEB, 'tests'), '/fix/': FIX, '/onnx/': MODELS,
  '/ort/': path.join(WEB, 'node_modules', 'onnxruntime-web', 'dist') };
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm',
  '.json': 'application/json', '.png': 'image/png', '.jpg': 'image/jpeg' };

function serve() {
  const srv = http.createServer((req, res) => {
    // cross-origin isolation, as the site will need for WASM threads
    const hdr = { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp', 'Cache-Control': 'no-store' };
    const url = decodeURIComponent(req.url.split('?')[0]);
    const pre = Object.keys(ROOTS).find(p => url.startsWith(p));
    const file = pre && path.resolve(ROOTS[pre], url.slice(pre.length));
    if (!file || !file.startsWith(path.resolve(ROOTS[pre])) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) {
      res.writeHead(404, hdr); res.end(); return;
    }
    hdr['Content-Type'] = TYPES[path.extname(file).toLowerCase()] || 'application/octet-stream';
    hdr['Content-Length'] = fs.statSync(file).size;
    res.writeHead(200, hdr);
    fs.createReadStream(file).pipe(res);
  });
  return new Promise(r => srv.listen(0, '127.0.0.1', () => r(srv)));
}

const iou = (a, b) => {
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])), iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy;
  return u > 0 ? ix * iy / u : 0;
};

// py, js: [{bbox, conf}] -> counts, matches at IoU >= 0.9, mean IoU of the matched, the unmatched ones
function compare(py, js) {
  const best = py.map(p => js.reduce((m, q) => Math.max(m, iou(p.bbox, q.bbox)), 0));
  const bestJ = js.map(q => py.reduce((m, p) => Math.max(m, iou(p.bbox, q.bbox)), 0));
  const m = best.filter(v => v >= 0.9);
  return {
    py: py.length, js: js.length, matched: m.length,
    mean_iou_matched: m.length ? m.reduce((s, v) => s + v, 0) / m.length : null,
    mean_best_iou: best.length ? best.reduce((s, v) => s + v, 0) / best.length : null,
    identical: JSON.stringify(py) === JSON.stringify(js),
    py_unmatched: py.filter((_, i) => best[i] < 0.9).map((p, i) => ({ ...p, best: +best[py.indexOf(p)].toFixed(3) })),
    js_unmatched: js.filter((_, i) => bestJ[i] < 0.9).map(q => ({ ...q, best: +bestJ[js.indexOf(q)].toFixed(3) })),
  };
}

const readJsonl = f => Object.fromEntries(fs.readFileSync(f, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l)).map(r => [r.image.replace(/\.(jpg|png)$/, ''), r.lines]));
const f2 = v => (v == null ? '-' : v.toFixed(3));
const ms = v => v.toFixed(0);

async function postOnly() {
  const { masksToLines } = await import(pathToFileURL(path.join(WEB, 'app', 'seg', 'polygons.js')).href);
  const D = path.join(FIX, 'debug');
  let same = 0, n = 0;
  const bad = [];
  for (const f of fs.readdirSync(D).filter(f => f.endsWith('.json'))) {
    const m = JSON.parse(fs.readFileSync(path.join(D, f), 'utf8'));
    const [th, tw] = m.mask_hw, bits = fs.readFileSync(path.join(D, f.replace('.json', '.masks.bin')));
    const rb = Math.ceil(th * tw / 8), masks = [];
    for (let k = 0; k < m.n_masks; k++) {
      // crop each mask to its extent, as upsampleMask hands the masks over
      let x0 = tw, y0 = th, x1 = -1, y1 = -1;
      const full = new Uint8Array(th * tw);
      for (let i = 0; i < th * tw; i++) if ((full[i] = (bits[k * rb + (i >> 3)] >> (7 - (i & 7))) & 1)) {
        const x = i % tw, y = (i - x) / tw; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
      }
      if (x1 < 0) { masks.push({ mask: null, conf: m.line_confs[k] }); continue; }
      const w = x1 - x0 + 1, h = y1 - y0 + 1, data = new Uint8Array(w * h);
      for (let y = 0; y < h; y++) data.set(full.subarray((y + y0) * tw + x0, (y + y0) * tw + x0 + w), y * w);
      masks.push({ mask: { x0, y0, w, h, data }, conf: m.line_confs[k] });
    }
    const lines = masksToLines(masks, [th, tw], m.image_shape);
    n++;
    if (JSON.stringify(lines) === JSON.stringify(m.lines)) same++; else bad.push(f);
  }
  console.log(`post-processing alone, on torch's masks: ${same} / ${n} panels give exactly the Python boxes${bad.length ? ' (differ: ' + bad.join(', ') + ')' : ''}`);
  return { same, n, bad };
}

(async () => {
  const post = await postOnly();
  const pyJpg = readJsonl(path.join(FIX, 'boxes_jpg.jsonl')), pyPng = readJsonl(path.join(FIX, 'boxes_png.jsonl'));
  const { chromium } = require(path.join(WEB, 'node_modules', 'playwright-core'));
  const srv = await serve();
  const port = srv.address().port;
  for (const model of models) {
    const browser = await chromium.launch({ executablePath: CHROME, headless: !argv.includes('--headed'),
      args: ['--enable-unsafe-webgpu', '--enable-features=WebGPUDeveloperFeatures', '--force_high_performance_gpu'] });
    const page = await browser.newPage();
    page.on('console', m => { if (m.type() === 'error' || m.type() === 'warning') console.log(`[${m.type()}] ${m.text()}`); });
    page.on('pageerror', e => console.log(`[pageerror] ${e.message}`));
    const t0 = Date.now();
    await page.goto(`http://127.0.0.1:${port}/tests/seg/test.html?model=${model}${only ? '&only=' + only : ''}`);
    await page.waitForFunction(() => document.title === 'DONE', null, { timeout: 60 * 60 * 1000, polling: 1000 });
    const out = await page.evaluate(() => window.result);
    await browser.close();
    if (out.error) { console.log('ERROR', out.error); process.exitCode = 1; continue; }
    const r = out.done;
    console.log(`\n== ${model}: session ${ms(r.load_ms)} ms, first lines() ${ms(r.first_lines_ms)} ms (shader compile), wall ${((Date.now() - t0) / 1000).toFixed(0)} s`);
    console.log('panel                 | px js-png max/mean | js-jpg   | jsJPEG-jpg | png-jpg  | pre768 | boxes: py  js  match  meanIoU | on JS panel: js match meanIoU | JS+JPEG: js match meanIoU | py png-vs-jpg: n match');
    const sum = { a: [], b: [], c: [], p: [], t: [], pf: [] };
    for (const f of r.frames) {
      sum.pf.push(f.panels_ms);
      for (const p of f.panels) {
        const py = pyJpg[p.name];
        p.cmp_py_jpg = compare(py, p.lines_on_py_jpg);
        p.cmp_js = compare(py, p.lines_on_js);
        p.cmp_js_jpeg = compare(py, p.lines_on_js_jpeg);
        p.cmp_python_png = compare(py, pyPng[p.name]);
        sum.a.push(p.cmp_py_jpg); sum.b.push(p.cmp_js); sum.c.push(p.cmp_js_jpeg); sum.p.push(p.cmp_python_png); sum.t.push(p.t_py_jpg);
        const d = x => `${x.max}/${x.mean.toFixed(4)}`;
        const a = p.cmp_py_jpg, b = p.cmp_js, c = p.cmp_js_jpeg, q = p.cmp_python_png;
        console.log(`${p.name.padEnd(21)} | ${d(p.px_js_vs_png).padEnd(18)} | ${d(p.px_js_vs_jpg).padEnd(8)} | ${d(p.px_jsjpeg_vs_jpg).padEnd(10)} | ${d(p.px_png_vs_jpg).padEnd(8)} | ${String(p.pre768_vs_torch.max).padEnd(6)} | ` +
          `${String(a.py).padStart(3)} ${String(a.js).padStart(3)} ${String(a.matched).padStart(5)}  ${f2(a.mean_iou_matched)}${a.identical ? ' =' : '  '} | ${String(b.js).padStart(3)} ${String(b.matched).padStart(5)} ${f2(b.mean_iou_matched)} | ` +
          `${String(c.js).padStart(3)} ${String(c.matched).padStart(5)} ${f2(c.mean_iou_matched)} | ${String(q.js).padStart(3)} ${String(q.matched).padStart(5)}`);
        for (const [tag, x] of [['py-jpg', a], ['js', b], ['js+jpeg', c]]) {
          if (x.py_unmatched.length || x.js_unmatched.length) {
            console.log(`    ${tag}: python only ${JSON.stringify(x.py_unmatched)}  js only ${JSON.stringify(x.js_unmatched)}`);
          }
        }
      }
    }
    const tot = xs => {
      const py = xs.reduce((s, x) => s + x.py, 0), js = xs.reduce((s, x) => s + x.js, 0), m = xs.reduce((s, x) => s + x.matched, 0);
      const ious = xs.filter(x => x.mean_iou_matched != null);
      const miou = ious.reduce((s, x) => s + x.mean_iou_matched * x.matched, 0) / Math.max(1, m);
      const worst = Math.max(...xs.map(x => Math.max(x.py - x.matched, x.js - x.matched)));
      return `python ${py}, js ${js}, matched ${m} (${(100 * m / py).toFixed(1)} %), mean IoU of matched ${miou.toFixed(4)}, identical panels ${xs.filter(x => x.identical).length}/${xs.length}, worst panel ${worst} unmatched`;
    };
    console.log(`\ntotals, JS on the Python JPEG panels: ${tot(sum.a)}`);
    console.log(`totals, JS end to end (JS panels):   ${tot(sum.b)}`);
    console.log(`totals, JS end to end + browser JPEG: ${tot(sum.c)}`);
    console.log(`totals, Python itself, PNG panel vs JPEG panel (the JPEG step's own effect): ${tot(sum.p)}`);
    const mean = (xs, k) => xs.reduce((s, x) => s + x[k], 0) / xs.length;
    console.log(`time per panel (on the Python JPEG panels): pre ${mean(sum.t, 'pre').toFixed(1)} ms, model ${mean(sum.t, 'model').toFixed(1)} ms, ` +
      `read-back ${mean(sum.t, 'readback').toFixed(1)} ms (${mean(sum.t, 'masks').toFixed(0)} masks), post ${mean(sum.t, 'post').toFixed(1)} ms`);
    console.log(`time per frame for panels(): ${(sum.pf.reduce((s, v) => s + v, 0) / sum.pf.length).toFixed(0)} ms (frames: ${r.frames.map(f => f.file + ' ' + ms(f.panels_ms)).join(', ')})`);
    r.post_only = post;
    fs.writeFileSync(path.join(FIX, `results_${model.replace(/\W+/g, '_')}.json`), JSON.stringify(r, null, 1));
  }
  srv.close();
})().catch(e => { console.error(e); process.exitCode = 1; });
