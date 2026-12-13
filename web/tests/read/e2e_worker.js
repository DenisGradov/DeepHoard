// Browser end-to-end run of web/app/read in a module Web Worker (as the site will run it): every fixture frame with
// every fixture surname, the CTC posteriors and e10 LLRs compared with Python on the way, a second pass for timing.
// Message in: { set: 'exact' | 'compact', threads }. Messages out: { log } and finally { done: result }.
import * as ort from '/ort/ort.webgpu.min.mjs';
import { createReader } from '/app/read/index.js';

const SETS = {
  exact: { encoder: 'e10_encoder_fp32.onnx', decoder: 'e10_decoder_fp16.onnx' },
  compact: { encoder: 'e10_encoder_q8f16.onnx', decoder: 'e10_decoder_q8f16.onnx' },
};
const log = (...a) => postMessage({ log: a.map(x => typeof x === 'string' ? x : JSON.stringify(x)).join(' ') });
const J = async u => (await fetch(u)).json();
const bin = async u => new Uint8Array(await (await fetch(u)).arrayBuffer());
const now = () => performance.now();

onmessage = async ev => {
  const { set, threads, limit } = ev.data;
  const R = { set, files: SETS[set], ort: ort.env.versions, isolated: crossOriginIsolated, frames: [], errors: [] };
  try {
    ort.env.wasm.wasmPaths = '/ort/';
    ort.env.wasm.numThreads = threads || 8;
    const ad = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    R.adapter = ad ? { vendor: ad.info?.vendor, architecture: ad.info?.architecture, description: ad.info?.description } : null;
    const [frames, queries, chars, tokenizer, processor, weights] = await Promise.all([
      J('/fx/frames.json'), J('/fx/queries.json'), J('/models/crnn_chars.json'), J('/e10/tokenizer.json'),
      J('/e10/processor_config.json'), J('/data/weights_v3.json')]);
    const t0 = now();
    const reader = await createReader({ ort, weights, models: { crnn: '/models/crnn_exact_fp32.onnx',
      encoder: '/models/' + SETS[set].encoder, decoder: '/models/' + SETS[set].decoder, crnnChars: chars, tokenizer, processor } });
    R.create_ms = now() - t0;
    log('reader created in', Math.round(R.create_ms), 'ms');
    const todo = limit ? frames.slice(0, limit) : frames;
    const load = async fr => ({ frame: fr.frame, panels: await Promise.all(fr.panels.map(async p => ({ name: p.name,
      image: { width: p.width, height: p.height, data: await bin('/fx/' + p.file) }, lines: p.lines.map(b => ({ bbox: b })) }))) });
    for (const pass of [1, 2]) {
      for (const fr of todo) {
        const input = await load(fr);
        const tf = now();
        const state = await reader.ctcFrame(input);
        const row = await reader.finishFrame(state, queries);
        const wall = now() - tf;
        if (pass === 2) { R.frames.find(f => f.id === fr.id).times2 = { ...reader.lastTimes, wall }; continue; }
        const rec = { id: fr.id, row, times1: { ...reader.lastTimes, wall }, items: reader.last.items.map(it => [it.img, it.text, it.c0, it.c1]), llr: reader.last.llr };
        // CTC posteriors against Python's (fp32 CUDA, TF32 off): max abs difference over every valid value
        const fid = fr.id.replace('/', '__');
        const st = await J(`/fx/ref/stages/${fid}.json`);
        if (st.Z_saved) {
          const Z = new Float32Array(await (await fetch(`/fx/ref/stages/${fid}.Z.f32`)).arrayBuffer());
          const [, T, C] = st.Z_shape;
          let md = 0, lensSame = true, argSame = 0, argN = 0;
          state.lps.forEach((lp, i) => {
            if (state.lens[i] !== st.lens[i]) { lensSame = false; return; }
            for (let t = 0; t < st.lens[i]; t++) {
              let a = 0, b = 0, ma = -Infinity, mb = -Infinity;
              for (let c = 0; c < C; c++) {
                const x = lp[t * C + c], y = Z[(i * T + t) * C + c];
                const d = Math.abs(x - y); if (d > md) md = d;
                if (x > ma) { ma = x; a = c; } if (y > mb) { mb = y; b = c; }
              }
              argN++; if (a === b) argSame++;
            }
          });
          rec.ctc = { max_abs: md, lens_same: lensSame, argmax_same: argSame, frames: argN };
        }
        R.frames.push(rec);
        log(pass, fr.id, Math.round(wall), 'ms', JSON.stringify(reader.lastTimes, (k, v) => typeof v === 'number' ? Math.round(v) : v));
      }
    }
    await reader.dispose();
  } catch (e) {
    R.errors.push(String(e && (e.stack || e.message) || e));
    log('ERROR', R.errors.at(-1));
  }
  postMessage({ done: R });
};
