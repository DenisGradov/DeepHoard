// End-to-end test of the web version as a visitor uses it: the built site (web/dist) served by web/tools/serve.py
// with the real models, driven in the installed Chrome (headless, WebGPU) by playwright-core.
//
//   python web/build.py
//   set DEEPHOARD_WEB_FIXTURES=<folder with seg/ and read/>      (real scans: never inside the repository)
//   set DEEPHOARD_WEB_MODELS_ROOT=<folder with v1/manifest.json>  (the assembled models)
//   set DEEPHOARD_WEB_SHOTS=<folder for screenshots>              (optional)
//   node web/tests/app/run.mjs [--headed] [--only exact|compact] [--port 8795]
//
// Steps: first visit (entry notice) -> exact set download with progress -> folder of the seg fixture frames set on
// the folder input -> run with 3 surnames, pause and continue -> finds -> page viewer -> CSV and JSON export ->
// the exported rows against the read half's reference rows (same best line, score within 0.07) -> reload: no model
// is downloaded again, the finds are still there -> "clear everything" -> compact set: download, run, compare ->
// 375 px wide view and the dark theme. Screenshots of the main states go to DEEPHOARD_WEB_SHOTS.
import { spawn, execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const WEB = path.resolve(HERE, '..', '..');
const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const need = k => process.env[k] || (console.error(`set ${k}`), process.exit(2));
const FX = need('DEEPHOARD_WEB_FIXTURES');
const MODELS = need('DEEPHOARD_WEB_MODELS_ROOT');
const SHOTS = process.env.DEEPHOARD_WEB_SHOTS || path.join(os.tmpdir(), 'deephoard_web_app_shots');
const OUT = path.join(SHOTS, 'out');
const CHROME = process.env.CHROME || 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const PORT = +opt('--port', '8795');
const SETS = opt('--only', '') ? [opt('--only', '')] : ['exact', 'compact'];
const FRAMES = path.join(FX, 'seg', 'frames');
const SURNAMES = ['Иванов', 'Петров', 'Шевченко'];
const SCORE_TOL = 0.07;
let TH = null;
fs.mkdirSync(OUT, { recursive: true });

let failures = 0;
const check = (ok, m) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${m}`); if (!ok) failures++; };
const readJsonl = p => fs.readFileSync(p, 'utf8').split('\n').filter(l => l.trim()).map(l => JSON.parse(l));

// the PC is shared: say what the GPU and the memory hold before a heavy run
try { console.log('nvidia-smi:', execFileSync('nvidia-smi', ['--query-gpu=name,memory.used,memory.total', '--format=csv,noheader'], { encoding: 'utf8' }).trim()); } catch { /* none */ }
console.log(`free RAM ${(os.freemem() / 2 ** 30).toFixed(1)} GB`);
if (os.freemem() < 5 * 2 ** 30) { console.error('less than 5 GB of free RAM: wait'); process.exit(3); }

// ---------------------------------------------------------------- the server (its log counts the model requests)
const server = spawn('python', [path.join(WEB, 'tools', 'serve.py'), '--models', MODELS, '--port', String(PORT)], { stdio: ['ignore', 'pipe', 'pipe'] });
const modelHits = [];
server.stderr.on('data', d => {
  for (const l of String(d).split('\n')) { const m = l.match(/"GET (\/models\/\S+) HTTP[^"]*" (\d+)/); if (m) modelHits.push({ url: m[1], status: +m[2] }); }
});
await new Promise((ok, no) => { server.stdout.once('data', ok); server.once('exit', c => no(new Error('server exited ' + c))); });
console.log('server pid', server.pid);
const BASE = `http://127.0.0.1:${PORT}`;

const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'dh-web-profile-'));
let ctx;
const shot = async (page, name, full = true) => { await page.screenshot({ path: path.join(SHOTS, name + '.png'), fullPage: full }); console.log('     screenshot', name); };
const now = () => Date.now();

async function waitText(page, sel, re, timeout) {
  await page.waitForFunction(([s, r]) => new RegExp(r).test(document.querySelector(s)?.textContent || ''), [sel, re.source], { timeout, polling: 250 });
}

async function idbFrames(page) {
  return page.evaluate(() => new Promise((ok, no) => {
    const r = indexedDB.open('deephoard-web');
    r.onsuccess = () => { const q = r.result.transaction('frames').objectStore('frames').getAll(); q.onsuccess = () => ok(q.result); q.onerror = () => no(q.error); };
    r.onerror = () => no(r.error);
  }));
}

async function download(page, set, tag) {
  await page.locator(`#set-${set}`).check();
  await page.waitForFunction(s => document.getElementById('models-ready').hidden && new RegExp(s === 'exact' ? '2[,.]0' : '0[,.]8').test(document.getElementById('dl-go').textContent), set, { timeout: 10000 });
  const label = await page.locator('#dl-go').textContent();
  console.log(`     download button: "${label}"`);
  const before = modelHits.length, t0 = now();
  await page.locator('#dl-go').click();
  await page.waitForFunction(() => +document.getElementById('dl-bar')?.value > 50e6, null, { timeout: 120000, polling: 200 });
  await shot(page, `03_download_${tag}`);
  if (set === 'compact') {
    // stop in the middle of a file and go on: the part must be continued with a Range request (206), not restarted
    await page.waitForFunction(() => +document.getElementById('dl-bar')?.value > 200e6, null, { timeout: 120000, polling: 100 });
    await page.locator('#dl-cancel').click();
    await waitText(page, '#dl-msg', /./, 30000);
    const stopped = await page.locator('#dl-msg').textContent();
    console.log('     stopped:', stopped, '| button:', await page.locator('#dl-go').textContent());
    check(/зупинено|is stopped/i.test(stopped) && !(await page.locator('#dl-msg.bad').count()), 'a stopped download says so plainly, not as an error');
    await page.locator('#dl-go').click();
  }
  await page.locator('#models-ready').waitFor({ state: 'visible', timeout: 20 * 60000 });
  const s = (now() - t0) / 1000;
  const got = modelHits.slice(before).filter(h => !h.url.endsWith('manifest.json'));
  console.log(`     ${set}: ${got.length} model files fetched in ${s.toFixed(0)} s: ${got.map(h => h.url.split('/').pop() + ' ' + h.status).join(', ')}`);
  if (set === 'compact') check(got.some(h => h.status === 206), `${set}: the stopped download went on with a Range request (206)`);
  check(!(await page.locator('#dl-msg.bad').count()), `${set}: download ended without an error message (${await page.locator('#dl-msg').textContent()})`);
  return { seconds: s, files: got.length };
}

async function runBook(page, set, { pause }) {
  await page.locator('#sn').fill(SURNAMES.join(', '));
  await page.locator('#scans-input').setInputFiles(FRAMES);
  await waitText(page, '#scans-msg', /\d/, 20000);
  console.log('     scans:', await page.locator('#scans-msg').textContent());
  await shot(page, `04_ready_${set}`);
  const t0 = now();
  await page.locator('#run-start').click();
  if (pause) {
    await waitText(page, '#run-status', /^\S+ 3 /, 10 * 60000);
    await page.locator('#run-pause').click();
    await waitText(page, '#run-status', /·.*(пауза|paused)/, 120000);
    const a = await page.locator('#run-status').textContent();
    await page.waitForTimeout(4000);
    const b = await page.locator('#run-status').textContent();
    check(a === b && await page.locator('#run-resume').isVisible(), `pause holds (${a})`);
    await shot(page, `05_paused_${set}`);
    await page.locator('#run-resume').click();
  }
  await waitText(page, '#run-status', /^\S+ 6 /, 10 * 60000);
  await shot(page, `06_running_${set}`);
  await page.locator('#run-start').waitFor({ state: 'visible', timeout: 20 * 60000 });
  const wall = (now() - t0) / 1000;
  console.log(`     run: ${await page.locator('#run-msg').textContent()} (${wall.toFixed(1)} s with model load${pause ? ' and a pause' : ''})`);
  return wall;
}

async function exportBoth(page, set) {
  const [dj] = await Promise.all([page.waitForEvent('download'), page.locator('#exp-json').click()]);
  const pj = path.join(OUT, `finds_${set}.json`); await dj.saveAs(pj);
  const [dc] = await Promise.all([page.waitForEvent('download'), page.locator('#exp-csv').click()]);
  const pc = path.join(OUT, `finds_${set}.csv`); await dc.saveAs(pc);
  const csv = fs.readFileSync(pc, 'utf8').trim().split(/\r?\n/);
  check(csv[0].replace(/^\ufeff/, '').startsWith('book,file,frame,surname'), `${set}: CSV has its header and ${csv.length - 1} finds`);
  return JSON.parse(fs.readFileSync(pj, 'utf8'));
}

const iou = (a, b) => {
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])), iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy;
  return u > 0 ? ix * iy / u : 0;
};

function compare(set, exp, refName) {
  const ref = new Map(readJsonl(path.join(FX, 'read', 'ref', refName)).map(r => [r.frame, r.q]));
  const th = exp.thresholds;
  let n = 0, same = 0, exact = 0, within = 0, flips = [], maxd = 0;
  const lines = [];
  for (const fr of exp.frames) {
    const rq = ref.get(fr.frame);
    if (!rq) { lines.push(`  no reference row for ${fr.frame}`); continue; }
    for (const sn of Object.keys(fr.q)) {
      const a = fr.q[sn], b = rq[sn];
      if (!b) continue;
      n++;
      const sl = a.image === b.image && iou(a.bbox, b.bbox) >= 0.5;
      const d = Math.abs(a.score - b.score);
      maxd = Math.max(maxd, d);
      if (sl) same++;
      if (JSON.stringify(a.bbox) === JSON.stringify(b.bbox) && a.image === b.image) exact++;
      if (d <= SCORE_TOL) within++;
      for (const [t, nm] of [[th.t5, 'possible'], [th.t2, 'sure']]) if ((a.score >= t) !== (b.score >= t)) flips.push(`${fr.frame} ${sn} ${nm}: ref ${b.score.toFixed(3)} -> app ${a.score.toFixed(3)}`);
      if (!sl || d > SCORE_TOL) lines.push(`  ${fr.frame} ${sn}: ref ${b.image} ${JSON.stringify(b.bbox)} ${b.score.toFixed(3)} | app ${a.image} ${JSON.stringify(a.bbox)} ${a.score.toFixed(3)} (IoU ${iou(a.bbox, b.bbox).toFixed(2)})`);
    }
  }
  console.log(`  ${set} vs ${refName}: pairs ${n}, same best line (same panel, IoU >= 0.5) ${same}/${n}, identical box ${exact}/${n}, score within ${SCORE_TOL} ${within}/${n} (max diff ${maxd.toFixed(3)}), threshold side changes ${flips.length}`);
  for (const l of lines) console.log(l);
  for (const f of flips) console.log('    flip', f);
  return { n, same, exact, within, maxd, flips: flips.length };
}


// The parity diagnostic: the same worker the page uses, on the same 12 frames, once with the program's own line boxes
// (read fixtures) instead of the line finder's, and once as the app runs. Tells the line finder's share of a
// difference from the rest of the pipeline.
// components of a JPEG (1 = grayscale): the program reads the luminance of a colour JPEG directly
// (cv2.IMREAD_GRAYSCALE), the browser decodes RGB and web/app/seg turns it into gray, so only grayscale sources give
// the program's panels to the pixel (web/tests/seg reports this as px_js_vs_png)
function jpegComponents(file) {
  const b = fs.readFileSync(file);
  for (let i = 2; i < b.length - 9;) {
    if (b[i] !== 0xff) { i++; continue; }
    const m = b[i + 1];
    if (m >= 0xc0 && m <= 0xcf && m !== 0xc4 && m !== 0xc8 && m !== 0xcc) return b[i + 9];
    i += 2 + b.readUInt16BE(i + 2);
  }
  return 0;
}
const GRAY = new Set(fs.readdirSync(FRAMES).filter(n => /\.jpe?g$/i.test(n) && jpegComponents(path.join(FRAMES, n)) === 1).map(n => n.replace(/\.[^.]+$/, '')));

async function diagnose(page, set) {
  const fr = JSON.parse(fs.readFileSync(path.join(FX, 'read', 'frames.json'), 'utf8'));
  const boxes = {};
  for (const f of fr) boxes[f.frame] = Object.fromEntries(f.panels.map(p => [p.name, p.lines]));
  await page.evaluate(() => { const i = document.createElement('input'); i.type = 'file'; i.multiple = true; i.id = 'diag-input'; i.hidden = true; document.body.appendChild(i); });
  await page.locator('#diag-input').setInputFiles(fs.readdirSync(FRAMES).map(n => path.join(FRAMES, n)));
  const res = await page.evaluate(async ({ set, boxes, surnames }) => {
    const app = document.querySelector('script[type=module][src*="/assets/app/"]').src;
    const root = document.getElementById('app');
    const w = new Worker(new URL('worker.js', app), { type: 'module' });
    let rid = 0; const pend = new Map();
    w.onmessage = e => { if (e.data.rid != null) { const p = pend.get(e.data.rid); pend.delete(e.data.rid); e.data.error ? p.no(new Error(e.data.error.message)) : p.ok(e.data.result); } };
    const call = (op, a = {}) => new Promise((ok, no) => { const id = ++rid; pend.set(id, { ok, no }); w.postMessage({ rid: id, op, ...a }); });
    await call('init', { ortUrl: root.dataset.ort, manifestUrl: root.dataset.manifest });
    await call('load', { set });
    const out = [];
    for (const f of document.getElementById('diag-input').files) {
      const stem = f.name.replace(/\.[^.]+$/, '');
      const a = await call('frame', { file: f, name: f.name, surnames, boxes: boxes[stem] });
      const b = await call('frame', { file: f, name: f.name, surnames });
      out.push({ frame: stem, q: a.row.q, lines: b.lines, ms_boxes: a.times.total, ms_full: b.times.total, times_full: b.times });
    }
    await call('unload');
    w.terminate();
    document.getElementById('diag-input').remove();
    return out;
  }, { set, boxes, surnames: SURNAMES });
  // line boxes: the app's against the program's, matched at IoU >= 0.9 as in web/tests/seg
  let np = 0, nj = 0, m = 0;
  for (const r of res) for (const [pn, js] of Object.entries(r.lines)) {
    const py = boxes[r.frame][pn] || [];
    np += py.length; nj += js.length;
    m += py.filter(b => js.some(j => iou(b, j) >= 0.9)).length;
  }
  console.log(`  ${set} line boxes of the app vs the program's: program ${np}, app ${nj}, matched at IoU >= 0.9 ${m} (${(100 * m / np).toFixed(1)} %)`);
  const t = k => Math.round(res.reduce((s, r) => s + (r.times_full[k] || 0), 0) / res.length);
  console.log(`  ${set} time per frame, ms (mean of 12, warm): decode ${t('decode')}, panels+JPEG ${t('panels')}, lines ${t('lines')}, reader ${t('read')}, crops ${t('crops')}, total ${t('total')}`);
  const gray = compare(set + ' with the program\'s boxes, grayscale sources only', { thresholds: TH, frames: res.filter(r => GRAY.has(r.frame)).map(r => ({ frame: r.frame, q: r.q })) }, 'rows_program.jsonl');
  return { gray, rows: compare(set + ' with the program\'s boxes', { thresholds: TH, frames: res.map(r => ({ frame: r.frame, q: r.q })) }, 'rows_program.jsonl'),
    boxes: { program: np, app: nj, matched: m }, ms_total_warm: t('total') };
}

const summary = {};
try {
  ctx = await chromium.launchPersistentContext(profile, {
    executablePath: CHROME, headless: !args.includes('--headed'), acceptDownloads: true, viewport: { width: 1280, height: 900 },
    args: ['--enable-unsafe-webgpu', '--enable-features=WebGPUDeveloperFeatures', '--force_high_performance_gpu'],
  });
  const page = ctx.pages()[0] || await ctx.newPage();
  page.on('dialog', d => d.accept());
  page.on('pageerror', e => console.log('pageerror', e.message));
  page.on('console', m => { if (m.type() === 'error') console.log('console error:', m.text()); });

  // ------------------------------------------------ first visit
  await page.goto(BASE + '/');
  await page.locator('#gate').waitFor({ state: 'visible' });
  await shot(page, '01_first_visit_gate');
  await page.keyboard.press('Escape');
  check(await page.locator('#gate').isVisible(), 'the entry notice does not close on Esc');
  await page.locator('#gate-ok').click();
  await page.locator('#app-models').waitFor({ state: 'visible', timeout: 30000 });
  check(await page.evaluate(() => crossOriginIsolated), 'the page is cross-origin isolated');
  console.log('     GPU check:', await page.locator('#gpu-check').textContent());
  check(modelHits.filter(h => !h.url.endsWith('manifest.json')).length === 0, 'nothing is downloaded before the button');
  await shot(page, '02_choose_set');

  for (const set of SETS) {
    console.log(`\n=== ${set}`);
    const dl = await download(page, set, set);
    const wall = await runBook(page, set, { pause: set === SETS[0] });
    await page.locator('#app-finds .find').first().waitFor({ timeout: 10000 });
    const nFinds = await page.locator('#app-finds .find').count();
    check(nFinds > 0, `${set}: ${nFinds} finds shown, crops: ${await page.locator('#app-finds .find .crop img').count()}`);
    await shot(page, `07_finds_${set}`);
    // the page viewer: the whole page with the line marked
    await page.locator('#finds-list [data-open]').first().click();
    await page.locator('#vw-box').waitFor({ state: 'visible', timeout: 15000 });
    await shot(page, `08_viewer_${set}`, false);
    await page.locator('#vw-close').click();
    // filters
    await page.locator('#f-mark').selectOption('sure');
    const nSure = await page.locator('#app-finds .find').count();
    await page.locator('#f-mark').selectOption('all');
    const nAll = await page.locator('#app-finds .find').count();
    await page.locator('#f-mark').selectOption('both');
    await page.locator('#f-sn').selectOption('шевченко');
    const nSn = await page.locator('#app-finds .find').count();
    await page.locator('#f-sn').selectOption('');
    check(nSure <= nFinds && nFinds <= nAll && nSn >= 1, `${set}: filters (sure ${nSure}, sure+maybe ${nFinds}, all ${nAll}, шевченко ${nSn})`);

    const exp = await exportBoth(page, set);
    TH = exp.thresholds;
    const recs = await idbFrames(page);
    const times = recs.map(r => r.times.total).sort((a, b) => a - b);
    const mean = xs => xs.reduce((s, x) => s + x, 0) / xs.length;
    const byFrame = recs.map(r => `${r.row.frame} ${r.times.total}`).join(', ');
    console.log(`     per frame ms: ${byFrame}`);
    summary[set] = {
      download: dl, wall_s: wall, frames: recs.length, finds: nFinds,
      ms_per_frame_mean: Math.round(mean(times)), ms_per_frame_median: times[times.length >> 1],
      ms_per_frame_two_page: Math.round(mean(recs.filter(r => r.geom.panels.length === 2).map(r => r.times.total))),
      ms_per_frame_one_page: Math.round(mean(recs.filter(r => r.geom.panels.length === 1).map(r => r.times.total))),
      vs_program: compare(set, exp, 'rows_program.jsonl'),
      vs_bf16: compare(set, exp, 'rows_dump.jsonl'),
    };
    // the line finder is not bit-exact (web/tests/seg: about 95 % of the boxes match at IoU >= 0.9), so the full app
    // is reported, and the pass/fail is on the run with the program's boxes, which isolates the rest of the pipeline
    const dg = await diagnose(page, set);
    summary[set].with_program_boxes = dg;
    check(dg.gray.n > 0 && dg.gray.same === dg.gray.n && dg.gray.within === dg.gray.n,
      `${set}: frames with pixel-exact panels (grayscale JPEG) and the program's boxes: same best line and score within ${SCORE_TOL} for all ${dg.gray.n} pairs`);
    check(dg.rows.flips === 0, `${set}: with the program's boxes no pair changes its side of a threshold (all ${dg.rows.n} pairs)`);

    // ------------------------------------------------ reload: nothing downloaded again, the finds stay
    const before = modelHits.length;
    await page.reload();
    await page.locator('#models-ready').waitFor({ state: 'visible', timeout: 60000 });
    await page.locator('#app-finds .find').first().waitFor({ timeout: 20000 });
    const again = modelHits.slice(before).filter(h => !h.url.endsWith('manifest.json'));
    check(again.length === 0, `${set}: after reload no model file is fetched (${again.length})`);
    check(await page.locator('#app-finds .find').count() === nFinds, `${set}: after reload the same ${nFinds} finds are shown`);
    check(!(await page.locator('#gate').isVisible()), 'the entry notice is not shown again');
    // the same folder again: every frame is already read, nothing to do
    await page.locator('#scans-input').setInputFiles(FRAMES);
    await waitText(page, '#scans-msg', /\d/, 20000);
    console.log('     same folder again:', await page.locator('#scans-msg').textContent());
    check(/(раніше|before): 12/.test(await page.locator('#scans-msg').textContent()), `${set}: the folder picked again is recognised as read`);

    if (set === 'exact' && SETS.includes('compact')) {
      // ------------------------------------------------ the narrow view and the dark theme with real finds
      await page.setViewportSize({ width: 375, height: 800 });
      await shot(page, '09_narrow_375');
      const over = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
      check(over <= 1, `375 px: no horizontal scroll (${over} px)`);
      await page.setViewportSize({ width: 1280, height: 900 });
      await page.emulateMedia({ colorScheme: 'dark' });
      await shot(page, '10_dark');
      await page.emulateMedia({ colorScheme: 'light' });
      // ------------------------------------------------ clear everything, then the compact set from scratch
      await page.locator('#app-settings summary').click();
      await shot(page, '11_settings');
      await page.locator('#s-clear').click();
      await page.locator('#models-choose').waitFor({ state: 'visible', timeout: 30000 });
      check(await page.locator('#app-finds').isHidden(), 'clear everything: the finds are gone');
      await page.locator('#app-settings summary').click();
    }
  }
} catch (e) {
  failures++;
  console.log('ERROR', e.stack || e);
  try { await ctx?.pages()[0]?.screenshot({ path: path.join(SHOTS, 'zz_error.png'), fullPage: true }); } catch { /* closed */ }
} finally {
  await ctx?.close().catch(() => {});
  server.kill();
  fs.rmSync(profile, { recursive: true, force: true });
}
fs.writeFileSync(path.join(OUT, 'summary.json'), JSON.stringify(summary, null, 1));
console.log('\nsummary', JSON.stringify(summary, null, 1));
if (failures) { console.log(`${failures} check(s) failed`); process.exitCode = 1; }
