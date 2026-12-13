// The engine worker of the web version: model files (download, check, keep, delete) and the search itself, off the
// page's thread. The page (app.js) talks to it with { rid, op, ... } and gets { rid, result } or { rid, error };
// progress comes as { ev, ... } without a rid.
//
//   init     { ortUrl, manifestUrl }  -> { manifest, kind, stored: {name: true}, parts: {name: bytes}, adapter, threads }
//   download { set }                  -> events { ev: 'dl', ... }; result when every file of the set is stored
//   cancel   {}                       stops a download (the part stays and is continued next time)
//   load     { set }                  -> { thresholds, ms }   (sessions made; the first frame compiles the shaders)
//   frame    { file, name, surnames, [boxes] } -> { row, geom, lines, crops, times }
//   unload   {}                       releases the sessions
//   remove   {}                       deletes every stored model file

import { openStore } from './store.js';
import { createEngine } from './engine.js';

let ort = null, manifest = null, store = null, engine = null, engineSet = null, abort = null, adapterInfo = null;

const post = (m, transfer) => postMessage(m, transfer || []);

async function init({ ortUrl, manifestUrl }) {
  if (!ort) {
    ort = await import(ortUrl);
    ort.env.wasm.wasmPaths = new URL('./', new URL(ortUrl, location.href)).href;
    // the CTC reader runs on WASM threads; they exist only on a cross-origin isolated page
    ort.env.wasm.numThreads = crossOriginIsolated ? Math.max(1, Math.min(8, navigator.hardwareConcurrency || 4)) : 1;
    ort.env.logLevel = 'error';
  }
  if (!adapterInfo && navigator.gpu) {
    const ad = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (ad) {
      const i = ad.info || {};
      adapterInfo = { description: i.description || '', vendor: i.vendor || '', architecture: i.architecture || '' };
      // the same adapter the check on the page names; onnxruntime-web makes its device from it
      ort.env.webgpu.adapter = ad;
      ort.env.webgpu.powerPreference = 'high-performance';
    }
  }
  const res = await fetch(manifestUrl, { cache: 'no-cache' });
  if (!res.ok) throw Object.assign(new Error(`manifest: HTTP ${res.status}`), { code: 'manifest' });
  manifest = await res.json();
  store = await openStore(manifest.version, new URL('./', new URL(manifestUrl, location.href)).href);
  const stored = {}, parts = {};
  for (const [name, info] of Object.entries(manifest.files)) {
    if (await store.has(name, info)) stored[name] = true;
    else { const b = await store.partBytes(name); if (b) parts[name] = b; }
  }
  return { manifest, kind: store.kind, stored, parts, adapter: adapterInfo, threads: ort.env.wasm.numThreads, isolated: crossOriginIsolated };
}

const setFiles = set => [...manifest.common, ...Object.values(manifest.sets[set])];

async function download({ set }) {
  const names = [...new Set(setFiles(set))];
  const todo = [];
  for (const n of names) if (!(await store.has(n, manifest.files[n]))) todo.push(n);
  const total = todo.reduce((s, n) => s + manifest.files[n].bytes, 0);
  let done = 0, last = 0;
  abort = new AbortController();
  const files = todo.map(n => ({ name: n, bytes: manifest.files[n].bytes, done: 0, state: 'wait' }));
  const send = force => {
    const t = performance.now();
    if (!force && t - last < 150) return;
    last = t;
    post({ ev: 'dl', done, total, files });
  };
  try {
    for (const f of files) {
      f.state = 'busy';
      send(true);
      await store.download(f.name, manifest.files[f.name], {
        signal: abort.signal,
        onBytes: (n, why) => { done += n; f.done += n; if (why === 'resume') f.state = 'busy'; send(false); },
      });
      f.state = 'ok';
      send(true);
    }
  } finally {
    abort = null;
  }
  return { total };
}

async function load({ set }) {
  if (engine && engineSet === set) return { thresholds: engine.thresholds, ms: 0 };
  if (engine) { await engine.dispose(); engine = null; }
  const t = performance.now();
  engine = await createEngine({ ort, store, manifest, set, onStep: step => post({ ev: 'load', step }) });
  engineSet = set;
  // env.webgpu.device is a Promise of the GPUDevice in onnxruntime-web 1.2x-1.3x. A lost device cannot be used again
  // by this onnxruntime instance: the sessions are dropped and the page asks for a reload.
  try {
    Promise.resolve(ort.env.webgpu.device).then(d => d?.lost?.then(info => {
      engine = null; engineSet = null;
      post({ ev: 'gpu-lost', message: info?.message || '' });
    })).catch(() => {});
  } catch { /* older ort: no device handle */ }
  return { thresholds: engine.thresholds, ms: performance.now() - t };
}

const ops = {
  init,
  download,
  load,
  cancel: async () => { abort?.abort(); return {}; },
  async frame({ file, name, surnames, boxes }) {
    if (!engine) throw Object.assign(new Error('models are not loaded'), { code: 'noengine' });
    return engine.frame({ file, name, surnames, boxes });
  },
  async unload() { if (engine) await engine.dispose(); engine = null; engineSet = null; return {}; },
  async remove() {
    if (engine) { await engine.dispose(); engine = null; engineSet = null; }
    await store.removeAll();
    return {};
  },
};

onmessage = async ev => {
  const { rid, op, ...args } = ev.data;
  try {
    const result = await ops[op](args);
    post({ rid, result });
  } catch (e) {
    // DOMExceptions carry a numeric legacy code: only our own string codes are passed on
    const code = e?.name === 'AbortError' ? 'abort' : (typeof e?.code === 'string' ? e.code : 'error');
    post({ rid, error: { code, name: e?.name || '', message: String(e?.message || e) } });
  }
};
