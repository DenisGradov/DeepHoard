// The web version on the main page of deephoard.org: requirements check, model download, folder of scans,
// surnames, the run, the finds. The search itself runs in worker.js; this file only drives the page.
// Texts come from web/content/<lang>.json ("app"), put into the page by web/build.py as #app-text.

import * as db from './db.js';
import { nrm } from './read/forms.js';

const root = document.getElementById('app');
const T = JSON.parse(document.getElementById('app-text').textContent);
const LANG = document.documentElement.lang || 'en';
const $ = id => document.getElementById(id);
const nf = new Intl.NumberFormat(LANG);
const nf1 = new Intl.NumberFormat(LANG, { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const IMAGE_EXT = /\.(jpe?g|png|webp|tiff?)$/i;
const PAGE = 60;                        // finds shown at once; "show more" adds as many again
const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' });

const S = {
  manifest: null, kind: null, stored: {}, parts: {}, set: 'exact', thresholds: null, loadedSet: null,
  book: null, files: [], fileById: new Map(), dir: null,
  frames: new Map(), names: {},         // fid -> frame record; normalised surname -> as typed
  running: false, paused: false, stopping: false, resume: null,
  shown: PAGE, urls: new Map(), failed: false,
};

// ------------------------------------------------------------------ small helpers
function t(key, vars = {}) {
  return String(T[key] ?? key).replace(/\{(\w+)\}/g, (m, k) => (k in vars ? vars[k] : m));
}
function esc(s) {
  return String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
}
function size(b) {
  if (b >= 5e8) return t('u_gb', { n: nf1.format(b / 1e9) });
  if (b >= 1e6) return t('u_mb', { n: nf.format(Math.round(b / 1e6)) });
  return t('u_kb', { n: nf.format(Math.max(1, Math.round(b / 1e3))) });
}
function dur(sec) {
  if (!isFinite(sec)) return '…';
  sec = Math.max(1, Math.round(sec));
  if (sec < 60) return t('u_s', { n: sec });
  const m = Math.round(sec / 60);
  if (m < 60) return t('u_min', { n: m });
  return t('u_h', { h: Math.floor(m / 60), m: m % 60 });
}
function msg(el, text, kind = '') {
  el.textContent = text || '';
  el.className = 'app-msg' + (kind ? ' ' + kind : '');
  el.hidden = !text;
}
function parseSurnames(s) {
  const out = [], seen = new Set();
  for (const w of s.split(/[,;\n\r]+/)) {
    const x = w.trim().replace(/\s+/g, ' ');
    const k = nrm(x);
    if (x && k && !seen.has(k)) { seen.add(k); out.push(x); }
  }
  return out;
}
const setFiles = set => [...new Set([...S.manifest.common, ...Object.values(S.manifest.sets[set])])];
const setBytes = set => setFiles(set).reduce((s, n) => s + S.manifest.files[n].bytes, 0);
const missingBytes = set => setFiles(set).filter(n => !S.stored[n]).reduce((s, n) => s + S.manifest.files[n].bytes - (S.parts[n] || 0), 0);
const setReady = set => setFiles(set).every(n => S.stored[n]);
const storedBytes = () => Object.keys(S.stored).reduce((s, n) => s + S.manifest.files[n].bytes, 0);

// ------------------------------------------------------------------ the worker
const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
let rid = 0;
const pending = new Map();
worker.onmessage = e => {
  const m = e.data;
  if (m.rid != null) {
    const p = pending.get(m.rid);
    pending.delete(m.rid);
    if (m.error) p.no(Object.assign(new Error(m.error.message), m.error)); else p.ok(m.result);
    return;
  }
  if (m.ev === 'dl') showDownload(m);
  else if (m.ev === 'load') msg($('run-msg'), t('loading_' + m.step));
  else if (m.ev === 'gpu-lost') { S.lost = true; S.stopping = true; S.loadedSet = null; msg($('run-msg'), t('gpu_lost'), 'bad'); }
};
worker.onerror = e => fail(t('fail_worker', { msg: e.message || '' }));
function call(op, args = {}) {
  return new Promise((ok, no) => { const id = ++rid; pending.set(id, { ok, no }); worker.postMessage({ rid: id, op, ...args }); });
}

// ------------------------------------------------------------------ requirements
function fail(text) {
  S.failed = true;
  const box = $('app-fail');
  box.innerHTML = `<p>${esc(text)}</p><p><a class="btn" href="${esc(root.dataset.download)}">${esc(t('fail_link'))}</a></p>`;
  box.hidden = false;
  for (const id of ['app-models', 'app-run', 'app-settings']) $(id).hidden = true;
}

async function check() {
  const ua = navigator.userAgent || '';
  const mobile = navigator.userAgentData?.mobile || /Android|iPhone|iPad|iPod|Mobile/i.test(ua) || (/Mac/i.test(navigator.platform || '') && navigator.maxTouchPoints > 1);
  if (mobile) return fail(t('fail_mobile'));
  if (!navigator.gpu) return fail(t('fail_webgpu'));
  let ad = null;
  try { ad = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }); } catch { /* none */ }
  if (!ad) return fail(t('fail_webgpu'));
  if (!globalThis.crossOriginIsolated) return fail(t('fail_isolated'));
  if (!globalThis.indexedDB) return fail(t('fail_store'));
  return true;
}

// ------------------------------------------------------------------ models
function renderModels() {
  const ready = setReady(S.set);
  $('app-models').hidden = S.failed || false;
  $('models-choose').hidden = ready;
  $('models-ready').hidden = !ready;
  for (const set of ['exact', 'compact']) {
    $('size-' + set).textContent = size(setBytes(set));
    $('set-' + set).checked = S.set === set;
    $('sset-' + set).checked = S.set === set;
  }
  const miss = missingBytes(S.set);
  const resume = setFiles(S.set).some(n => S.parts[n]);
  $('dl-go').textContent = t(resume ? 'dl_resume' : 'dl_btn', { size: size(miss) });
  $('models-ready').textContent = t('models_ready', { set: t('set_' + S.set), size: size(setBytes(S.set)) });
  $('s-stored').textContent = t('s_stored', { size: size(storedBytes()), where: t('where_' + S.kind) });
  $('run-start').disabled = !ready || S.running;
}

function showDownload(m) {
  $('dl-box').hidden = false;
  const p = $('dl-bar');
  p.max = m.total || 1;
  p.value = Math.max(0, m.done);
  const now = performance.now();
  const st = S.dl || (S.dl = { t0: now, d0: m.done });
  const rate = (m.done - st.d0) / Math.max(0.001, (now - st.t0) / 1000);
  $('dl-text').textContent = t('dl_progress', {
    done: size(Math.max(0, m.done)), total: size(m.total), speed: rate > 0 ? size(rate) : '…',
    left: rate > 0 ? dur((m.total - m.done) / rate) : '…' });
  $('dl-files').innerHTML = m.files.map(f => {
    const pct = f.bytes ? Math.floor(100 * Math.max(0, f.done) / f.bytes) : 0;
    const state = f.state === 'ok' ? t('dl_ok') : f.state === 'busy' ? `${pct} %` : t('dl_wait');
    return `<li class="${f.state}"><span>${esc(f.name)}</span><span>${esc(size(f.bytes))}</span><span>${esc(state)}</span></li>`;
  }).join('');
}

async function download() {
  const btn = $('dl-go');
  msg($('dl-msg'), '');
  const need = missingBytes(S.set);
  btn.disabled = true;
  try {
    // ask first, so the browser does not wipe 2 GB when the disk gets full
    let persisted = false;
    try { persisted = await navigator.storage?.persist?.(); } catch { /* not offered */ }
    const est = await navigator.storage?.estimate?.();
    if (est && est.quota) {
      const free = est.quota - (est.usage || 0);
      if (free < need * 1.05) { msg($('dl-msg'), t('quota_low', { need: size(need), free: size(Math.max(0, free)) }), 'bad'); return; }
    }
    $('dl-note').hidden = !!persisted;
    $('dl-cancel').hidden = false;
    S.dl = null;
    await call('download', { set: S.set });
    await refreshStored();
    msg($('dl-msg'), t('dl_done'), 'ok');
    $('dl-box').hidden = true;
  } catch (e) {
    await refreshStored().catch(() => {});
    const code = e.code === 'abort' ? 'dl_stopped' : e.code === 'quota' ? 'dl_quota' : e.code === 'checksum' ? 'dl_checksum'
      : e.code === 'http' ? 'dl_http' : 'dl_net';
    msg($('dl-msg'), t(code, { msg: e.message }), e.code === 'abort' ? '' : 'bad');
  } finally {
    btn.disabled = false;
    $('dl-cancel').hidden = true;
    renderModels();
  }
}

async function refreshStored() {
  const r = await call('init', { ortUrl: root.dataset.ort, manifestUrl: root.dataset.manifest });
  S.manifest = r.manifest; S.kind = r.kind; S.stored = r.stored; S.parts = r.parts;
  return r;
}

async function ensureLoaded() {
  if (S.loadedSet === S.set) return;
  msg($('run-msg'), t('loading_json'));
  const r = await call('load', { set: S.set });
  S.loadedSet = S.set;
  S.thresholds = r.thresholds;
  await db.set('thresholds', r.thresholds);
  msg($('run-msg'), '');
}

// ------------------------------------------------------------------ scans
async function walkHandle(dir, prefix, out) {
  for await (const [name, h] of dir.entries()) {
    if (h.kind === 'directory') await walkHandle(h, prefix + name + '/', out);
    else out.push({ path: prefix + name, get: () => h.getFile() });
  }
}

function walkEntry(entry, prefix, out) {
  return new Promise(ok => {
    if (entry.isFile) { entry.file(f => { out.push({ path: prefix + entry.name, file: f }); ok(); }, () => ok()); return; }
    const rd = entry.createReader(), all = [];
    const more = () => rd.readEntries(async es => {
      if (es.length) { all.push(...es); more(); return; }
      for (const e of all) await walkEntry(e, prefix + entry.name + '/', out);
      ok();
    }, () => ok());
    more();
  });
}

// items: [{ path (inside the book), file | get }], book: the folder name
async function useScans(book, items, dir = null) {
  if (S.running) return;                      // dropped while a run goes on: the run keeps its folder
  const pdf = items.filter(x => /\.pdf$/i.test(x.path)).length;
  const imgs = items.filter(x => IMAGE_EXT.test(x.path)).sort((a, b) => collator.compare(a.path, b.path));
  const files = [];
  for (const it of imgs) {
    const f = it.file || await it.get();
    files.push({ path: it.path, file: f, fid: db.fid(book, it.path, f.size, f.lastModified) });
  }
  S.book = book; S.files = files; S.dir = dir;
  S.fileById = new Map(files.map(f => [f.fid, f.file]));
  if (dir) await db.set('dir', { book, handle: dir }).catch(() => {});
  const keys = parseSurnames($('sn').value).map(nrm);
  const done = files.filter(f => { const r = S.frames.get(f.fid); return r && keys.length && keys.every(k => r.searched.includes(k)); }).length;
  let text = files.length ? t('picked', { book, n: nf.format(files.length) }) + (done ? t('picked_done', { n: nf.format(done) }) : '') : t('picked_none');
  if (pdf) text += ' ' + t('picked_pdf', { n: nf.format(pdf) });
  msg($('scans-msg'), text, files.length ? '' : 'bad');
  $('run-start').disabled = !setReady(S.set) || !files.length;
}

async function pickFolder() {
  if (window.showDirectoryPicker) {
    let dir;
    try { dir = await window.showDirectoryPicker({ id: 'deephoard-scans', mode: 'read' }); } catch { return; }   // cancelled
    const out = [];
    await walkHandle(dir, '', out);
    return useScans(dir.name, out, dir);
  }
  $('scans-input').click();
}

function onInput(e) {
  const list = [...e.target.files];
  if (!list.length) return;
  const book = (list[0].webkitRelativePath || '').split('/')[0] || t('book_unnamed');
  useScans(book, list.map(f => ({ path: (f.webkitRelativePath || f.name).split('/').slice(1).join('/') || f.name, file: f })));
  e.target.value = '';
}

async function onDrop(e) {
  e.preventDefault();
  $('scans-drop').classList.remove('over');
  const items = [...(e.dataTransfer?.items || [])].filter(i => i.kind === 'file');
  if (!items.length) return;
  // a dropped folder: its own name is the book; loose files: one book called after the first file's folder
  const first = items[0].webkitGetAsEntry?.();
  if (items.length === 1 && first?.isDirectory) {
    const handle = await items[0].getAsFileSystemHandle?.().catch(() => null);
    const out = [];
    if (handle && handle.kind === 'directory') { await walkHandle(handle, '', out); return useScans(handle.name, out, handle); }
    const rd = first.createReader(), all = [];
    await new Promise(ok => { const more = () => rd.readEntries(es => { if (es.length) { all.push(...es); more(); } else ok(); }, ok); more(); });
    for (const en of all) await walkEntry(en, '', out);
    return useScans(first.name, out);
  }
  const out = [];
  for (const it of items) { const en = it.webkitGetAsEntry?.(); if (en) await walkEntry(en, '', out); else { const f = it.getAsFile(); if (f) out.push({ path: f.name, file: f }); } }
  useScans(t('book_unnamed'), out);
}

// ------------------------------------------------------------------ the run
function status(done, total, t0, ran, extra = '') {
  const el = $('run-status');
  const mins = (performance.now() - t0) / 60000;
  const rate = ran && mins > 0 ? ran / mins : 0;
  const left = rate ? (total - done) / rate * 60 : NaN;
  $('run-bar').max = total || 1;
  $('run-bar').value = done;
  $('run-bar').hidden = false;
  el.textContent = t('st_frame', { n: nf.format(done), total: nf.format(total) })
    + (rate ? ' · ' + t('st_rate', { r: nf1.format(rate) }) + (done < total ? ' · ' + t('st_left', { t: dur(left) }) : '') : '') + extra;
}

function runButtons() {
  $('run-start').hidden = S.running;
  $('run-pause').hidden = !S.running || S.paused;
  $('run-resume').hidden = !S.running || !S.paused;
  $('run-stop').hidden = !S.running;
  $('run-start').disabled = !setReady(S.set) || !S.files.length;
  for (const el of ['sn', 'scans-pick', 'sset-exact', 'sset-compact', 's-delete', 's-clear']) $(el).disabled = S.running;
}

async function run() {
  if (S.running) return;                      // a double click must not start a second loop over the same frames
  const typed = parseSurnames($('sn').value);
  if (!typed.length) return msg($('run-msg'), t('need_sn'), 'bad');
  if (!S.files.length) return msg($('run-msg'), t('need_scans'), 'bad');
  if (S.lost) return msg($('run-msg'), t('gpu_lost'), 'bad');   // this page cannot get the card back: reload
  S.running = true; S.paused = false; S.stopping = false;
  runButtons();
  const book = S.book, files = S.files;       // a folder picked or dropped meanwhile does not change this run
  const bad = [];
  try {
    for (const s of typed) S.names[nrm(s)] = s;
    await db.set('surnames', $('sn').value);
    await db.set('names', S.names);
    await ensureLoaded();
    const todo = [];
    let skipped = 0;
    for (const f of files) {
      const rec = S.frames.get(f.fid);
      const need = rec ? typed.filter(s => !rec.searched.includes(nrm(s))) : typed;
      if (need.length) todo.push({ f, need }); else skipped++;
    }
    const total = files.length;
    let done = skipped, ran = 0;
    const t0 = performance.now();
    msg($('run-msg'), t('keep_open'));
    status(done, total, t0, 0);
    for (const { f, need } of todo) {
      if (S.paused) {
        status(done, total, t0, ran, ' · ' + t('st_paused'));
        await new Promise(ok => { S.resume = ok; });
      }
      if (S.stopping) break;
      let res;
      try {
        res = await call('frame', { file: f.file, name: f.path, surnames: need });
      } catch (e) {
        if (e.code === 'noengine' || /device|GPU|memory/i.test(e.message)) throw e;
        bad.push(f.path);
        done++;
        continue;
      }
      const old = S.frames.get(f.fid);
      const rec = {
        fid: f.fid, book, path: f.path, size: f.file.size, mtime: f.file.lastModified, set: S.set, at: Date.now(),
        searched: [...new Set([...(old?.searched || []), ...need.map(nrm)])],
        row: { frame: res.row.frame, n_lines: res.row.n_lines, q: { ...(old?.row.q || {}), ...res.row.q } },
        geom: res.geom, times: { total: Math.round(res.times.total) },
      };
      await db.putFrame(rec, res.crops);
      S.frames.set(rec.fid, rec);
      done++; ran++;
      status(done, total, t0, ran, bad.length ? ' · ' + t('st_bad', { n: bad.length }) : '');
      if (Object.values(res.row.q).some(q => q.score >= S.thresholds.t5)) renderFinds();
    }
    const tail = bad.length ? ' ' + t('st_bad_list', { n: bad.length, first: bad[0] }) : '';
    if (S.lost) msg($('run-msg'), t('gpu_lost'), 'bad');
    else msg($('run-msg'), (S.stopping ? t('st_stopped') : t('st_done', { n: nf.format(done) })) + tail, S.stopping ? '' : 'ok');
  } catch (e) {
    if (S.lost) msg($('run-msg'), t('gpu_lost'), 'bad');
    else msg($('run-msg'), e.code === 'noengine' || S.loadedSet === null ? t('load_err', { msg: e.message }) : t('run_err', { msg: e.message }), 'bad');
    S.loadedSet = null;
  } finally {
    S.running = false; S.paused = false; S.stopping = false;
    runButtons();
    renderFinds();
  }
}

// ------------------------------------------------------------------ finds
function level(score) {
  const th = S.thresholds;
  return score >= th.t2 ? 'sure' : score >= th.t5 ? 'cand' : 'low';
}

function allFinds() {
  const fsn = $('f-sn').value, fm = $('f-mark').value, out = [];
  if (!S.thresholds) return out;
  for (const rec of S.frames.values()) {
    for (const [sn, q] of Object.entries(rec.row.q)) {
      if (fsn && sn !== fsn) continue;
      const lv = level(q.score);
      if (fm === 'sure' && lv !== 'sure') continue;
      if (fm === 'both' && lv === 'low') continue;
      out.push({ rec, sn, q, lv });
    }
  }
  return out.sort((a, b) => b.q.score - a.q.score);
}

async function cropUrl(fid, sn) {
  const k = db.cropKey(fid, sn);
  if (S.urls.has(k)) return S.urls.get(k);
  const c = await db.crop(k);
  const v = c ? { url: URL.createObjectURL(c.blob), box: c.box } : null;
  S.urls.set(k, v);
  return v;
}

function renderFilters() {
  const keys = new Set();
  for (const rec of S.frames.values()) for (const k of Object.keys(rec.row.q)) keys.add(k);
  const sel = $('f-sn'), cur = sel.value;
  sel.innerHTML = `<option value="">${esc(t('f_all'))}</option>` +
    [...keys].sort(collator.compare).map(k => `<option value="${esc(k)}">${esc(S.names[k] || k)}</option>`).join('');
  sel.value = keys.has(cur) ? cur : '';
}

let renderSeq = 0;
async function renderFinds() {
  const seq = ++renderSeq;
  renderFilters();
  const list = allFinds();
  const box = $('finds-list');
  $('app-finds').hidden = S.frames.size === 0;
  const count = list.filter(x => x.lv !== 'low').length;
  $('finds-count').textContent = nf.format(count);
  if (!list.length) {
    box.innerHTML = `<p class="muted">${esc(t('none'))}</p>`;
    $('finds-more').hidden = true;
    return;
  }
  const part = list.slice(0, S.shown);
  const html = [];
  for (const it of part) {
    const { rec, sn, q, lv } = it;
    const c = lv === 'low' ? null : await cropUrl(rec.fid, sn);
    if (seq !== renderSeq) return;            // a newer render started meanwhile
    let pic = '';
    if (c) {
      const [x0, , x1] = c.box, w = x1 - x0;
      const [s0, s1] = q.span_x || [q.bbox[0], q.bbox[2]];
      const l = Math.max(0, (s0 - x0) / w * 100), r = Math.min(100, (s1 - x0) / w * 100);
      pic = `<div class="crop"><img src="${c.url}" alt="${esc(t('crop_alt', { sn: S.names[sn] || sn }))}"><span class="hl" style="left:${l.toFixed(2)}%;width:${(r - l).toFixed(2)}%"></span></div>`;
    }
    const tx = q.text || '', m = q.mark || [0, 0];
    html.push(`<article class="find ${lv}">
<div class="h"><span class="lvl ${lv}">${esc(t('lv_' + lv))}</span><b>${esc(S.names[sn] || sn)}</b><span class="muted">${esc(t('form', { form: q.form }))}</span>
<span class="where">${esc(rec.book)} / ${esc(rec.path)}${q.split ? ' · ' + esc(t('split')) : ''}</span>
<button type="button" class="btn small ghost" data-open="${esc(rec.fid)}" data-sn="${esc(sn)}" aria-label="${esc(t('open') + ': ' + (S.names[sn] || sn) + ', ' + rec.path)}">${esc(t('open'))}</button></div>
${pic}<div class="tx">${esc(tx.slice(0, m[0]))}<mark>${esc(tx.slice(m[0], m[1]))}</mark>${esc(tx.slice(m[1]))}</div></article>`);
  }
  box.innerHTML = html.join('');
  $('finds-more').hidden = list.length <= S.shown;
}

async function fileFor(rec) {
  const f = S.fileById.get(rec.fid);
  if (f) return f;
  // a folder picked with showDirectoryPicker on an earlier visit: ask for it again, find the file by its path
  const d = await db.get('dir').catch(() => null);
  if (d && d.book === rec.book && d.handle?.requestPermission) {
    try {
      if ((await d.handle.requestPermission({ mode: 'read' })) !== 'granted') return null;
      let h = d.handle;
      const parts = rec.path.split('/');
      for (const p of parts.slice(0, -1)) h = await h.getDirectoryHandle(p);
      const file = await (await h.getFileHandle(parts.at(-1))).getFile();
      if (file.size === rec.size && file.lastModified === rec.mtime) return file;
    } catch { /* moved or renamed */ }
  }
  return null;
}

async function openPage(fid, sn) {
  const rec = S.frames.get(fid), q = rec?.row.q[sn];
  if (!q) return;
  const dlg = $('viewer');
  $('vw-title').textContent = `${rec.book} / ${rec.path}`;
  const img = $('vw-img'), box = $('vw-box'), note = $('vw-note');
  img.removeAttribute('src');
  box.hidden = true;
  if (!dlg.open) dlg.showModal();
  const file = await fileFor(rec);
  if (!file) { msg(note, t('page_need', { book: rec.book })); img.hidden = true; return; }
  msg(note, '');
  img.hidden = false;
  if (S.viewUrl) URL.revokeObjectURL(S.viewUrl);
  S.viewUrl = URL.createObjectURL(file);
  img.src = S.viewUrl;
  const g = rec.geom, p = g.panels.find(x => x.name === q.image) || g.panels[0];
  const s = g.fh / p.h;                         // panel pixels -> frame pixels (the panel is the frame part resized)
  const [x0, y0, x1, y1] = q.bbox;
  const X0 = p.x0 + x0 * s, X1 = p.x0 + x1 * s, Y0 = y0 * s, Y1 = y1 * s;
  Object.assign(box.style, { left: `${X0 / g.fw * 100}%`, top: `${Y0 / g.fh * 100}%`, width: `${(X1 - X0) / g.fw * 100}%`, height: `${(Y1 - Y0) / g.fh * 100}%` });
  img.onload = () => { box.hidden = false; box.scrollIntoView({ block: 'center', inline: 'center' }); };
  img.onerror = () => msg(note, t('page_cannot'), 'bad');
}

// ------------------------------------------------------------------ export
function save(name, type, text) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name;
  document.body.appendChild(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
}

function exportCsv() {
  // text that a spreadsheet would run as a formula (a file named "=HYPERLINK(...).jpg") gets a leading apostrophe
  const cell = v => {
    let s = v == null ? '' : String(v);
    if (/^[=+\-@\t\r]/.test(s) && !/^-?\d+(\.\d+)?$/.test(s)) s = "'" + s;
    return /[",\n\r;]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
  };
  const head = ['book', 'file', 'frame', 'surname', 'form', 'mark', 'score', 'text', 'panel', 'bbox', 'span_x', 'model_set'];
  const rows = [head.join(',')];
  for (const { rec, sn, q, lv } of allFinds()) {
    rows.push([rec.book, rec.path, rec.row.frame, S.names[sn] || sn, q.form, lv === 'sure' ? 'sure' : lv === 'cand' ? 'possible' : 'weak',
      q.score.toFixed(4), q.text, q.image, q.bbox.join(' '), (q.span_x || []).join(' '), rec.set].map(cell).join(','));
  }
  save('deephoard-finds.csv', 'text/csv;charset=utf-8', '﻿' + rows.join('\r\n') + '\r\n');
}

function exportJson() {
  const frames = [...S.frames.values()].sort((a, b) => collator.compare(a.book + '\n' + a.path, b.book + '\n' + b.path))
    .map(r => ({ book: r.book, file: r.path, size: r.size, mtime: r.mtime, model_set: r.set, ...r.row }));
  save('deephoard-finds.json', 'application/json', JSON.stringify({
    app: 'DeepHoard web', models: S.manifest?.version, thresholds: S.thresholds,
    surnames: S.names, note: t('finds_note'), frames }, null, 1));
}

// ------------------------------------------------------------------ settings
async function chooseSet(set) {
  S.set = set;
  await db.set('set', set);
  renderModels();
  runButtons();
}

async function removeModels() {
  if (!confirm(t('confirm_delete'))) return;
  await call('remove');
  S.loadedSet = null;
  await refreshStored();
  renderModels(); runButtons();
}

async function clearAll() {
  if (!confirm(t('confirm_clear'))) return;
  await call('remove').catch(() => {});
  await db.clearAll();
  for (const v of S.urls.values()) if (v) URL.revokeObjectURL(v.url);
  S.urls.clear(); S.frames.clear(); S.names = {}; S.loadedSet = null; S.thresholds = null;
  $('sn').value = '';
  await refreshStored();
  renderModels(); runButtons(); renderFinds();
}

// ------------------------------------------------------------------ start
async function start() {
  root.classList.add('on');
  // what is kept from earlier visits is shown even where the search cannot run
  try {
    const [sn, set, names, th, frames] = await Promise.all([db.get('surnames'), db.get('set'), db.get('names'), db.get('thresholds'), db.allFrames()]);
    if (typeof sn === 'string') $('sn').value = sn;
    if (set === 'exact' || set === 'compact') S.set = set;
    S.names = names || {}; S.thresholds = th || null;
    for (const r of frames) S.frames.set(r.fid, r);
  } catch { /* no IndexedDB: check() says so */ }
  renderFinds();
  if ((await check()) !== true) return;
  try {
    await refreshStored();
  } catch (e) {
    return fail(e.code === 'nostore' ? t('fail_store') : t('fail_manifest', { msg: e.message }));
  }
  $('app-run').hidden = false;
  renderModels();
  runButtons();

  for (const set of ['exact', 'compact']) {
    $('set-' + set).addEventListener('change', () => chooseSet(set));
    $('sset-' + set).addEventListener('change', () => chooseSet(set));
  }
  $('dl-go').addEventListener('click', download);
  $('dl-cancel').addEventListener('click', () => call('cancel'));
  $('scans-pick').addEventListener('click', pickFolder);
  $('scans-input').addEventListener('change', onInput);
  const drop = $('scans-drop');
  drop.addEventListener('dragover', e => { e.preventDefault(); drop.classList.add('over'); });
  drop.addEventListener('dragleave', () => drop.classList.remove('over'));
  drop.addEventListener('drop', onDrop);
  $('sn').addEventListener('change', () => db.set('surnames', $('sn').value));
  $('run-start').addEventListener('click', run);
  $('run-pause').addEventListener('click', () => { S.paused = true; runButtons(); msg($('run-msg'), t('st_pausing')); });
  $('run-resume').addEventListener('click', () => { S.paused = false; runButtons(); msg($('run-msg'), t('keep_open')); S.resume?.(); S.resume = null; });
  $('run-stop').addEventListener('click', () => { S.stopping = true; S.paused = false; S.resume?.(); S.resume = null; msg($('run-msg'), t('st_stopping')); });
  $('f-sn').addEventListener('change', () => { S.shown = PAGE; renderFinds(); });
  $('f-mark').addEventListener('change', () => { S.shown = PAGE; renderFinds(); });
  $('finds-more').addEventListener('click', () => { S.shown += PAGE; renderFinds(); });
  $('finds-list').addEventListener('click', e => { const b = e.target.closest('[data-open]'); if (b) openPage(b.dataset.open, b.dataset.sn); });
  $('exp-csv').addEventListener('click', exportCsv);
  $('exp-json').addEventListener('click', exportJson);
  $('s-delete').addEventListener('click', removeModels);
  $('s-clear').addEventListener('click', clearAll);
  $('vw-close').addEventListener('click', () => $('viewer').close());
  $('vw-zoom').addEventListener('click', () => {
    const z = $('vw-img').classList.toggle('zoom');
    $('vw-zoom').textContent = t(z ? 'unzoom' : 'zoom');
    if (!$('vw-box').hidden) $('vw-box').scrollIntoView({ block: 'center', inline: 'center' });
  });
  addEventListener('beforeunload', e => { if (S.running) { e.preventDefault(); e.returnValue = ''; } });
}

start();
