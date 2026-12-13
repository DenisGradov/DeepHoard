// DeepHoard web reader: panels of a frame + their text-line boxes + surnames -> the scored result of the frame,
// the same row as one line of the program's runs/<film>.jsonl (the v3 search of deephoard/search.py, without
// record binding, profiles and traps). Runs in a page or a Web Worker (no DOM).
//
// ---------------------------------------------------------------- interface
//
//   import { createReader } from './read/index.js';
//   const reader = await createReader({
//     ort,                       // the onnxruntime-web module (ort.webgpu.min.mjs), env already set by the caller
//                                // (ort.env.wasm.wasmPaths, ort.env.wasm.numThreads)
//     models: {
//       crnn: <url | ArrayBuffer | Uint8Array>,       // crnn_exact_fp32.onnx (CTC reader, exact batched graph)
//       encoder: <url | ArrayBuffer | Uint8Array>,    // e10_encoder_fp32.onnx ("exact") or e10_encoder_q8f16.onnx ("compact")
//       decoder: <url | ArrayBuffer | Uint8Array>,    // e10_decoder_fp16.onnx ("exact") or e10_decoder_q8f16.onnx ("compact")
//       crnnChars: [..],         // crnn_chars.json (class id -> character, '' for the blank)
//       tokenizer: {..},         // models/e10/tokenizer.json, parsed
//       processor: {..},         // optional: models/e10/processor_config.json, parsed (default: the e10 values)
//     },
//     weights: {..},             // data/weights_v3.json, parsed
//     options: {                 // all optional
//       newForms: false,         // as --new-forms (false = the program's default)
//       split: true,             // false = --no-split
//       crnnBatch: 32,           // lines per CTC reader run (the program's --crnn-batch)
//       encBatch: 4, decBatch: 16,
//       gpuEP: 'webgpu',         // execution provider of e10 ('wasm' works too, slowly)
//       crnnEP: 'wasm',          // the CTC reader: WASM with threads (its LSTM is one GPU dispatch per time step)
//     },
//   });
//   const row = await reader.readFrame({
//     frame: '007801098_00600',  // optional: default textnorm.frame_of(first panel name)
//     panels: [{ name: '007801098_00600_L.jpg',                       // the panel image name of boxes.jsonl
//                image: { width, height, data: Uint8Array },          // 8-bit grayscale, width x height
//                lines: [{ bbox: [x0, y0, x1, y1] }, ...] }, ...],    // as boxes.jsonl ([x0, y0, x1, y1] also accepted)
//     surnames: ['Иванов', 'Петров'],                                 // as typed; normalised like the program
//   });
//   // row = { frame, n_lines, q: { <normalised surname>: { form, image, bbox, span_x, text, mark, [split],
//   //         score, score_base, crnn, crnn2, crnn_single, crnn_split, llr, top } } }
//   reader.thresholds   // { t5: threshold_5pct, t2: threshold_2pct }: a page is a find when score >= t5
//   reader.lastTimes    // ms of the last frame: { image, ctc, keyword, e10_image, e10_encoder, e10_decoder, total }
//   await reader.dispose();
//
// Lower-level steps, for a page that wants the CTC reader (WASM, CPU) of the next frame to run while e10 (GPU) works
// on this one in another worker: reader.ctcFrame(frame) -> state (posteriors as transferable Float32Arrays) and
// reader.finishFrame(state). A reader created with models.encoder / decoder missing can only run ctcFrame.
// Within one reader the steps run one after the other: onnxruntime-web runs one session at a time.

import { nrm } from './forms.js';
import { Tokenizer } from './tokenizer.js';
import { FrameLogic, frameOf } from './search.js';
import { gray, crnnLine, crnnNormalize, e10Crop, stitched, e10Resize, e10Normalize } from './image.js';

const E10_DEFAULT = { size: { height: 182, width: 1022 }, image_mean: [0.485, 0.456, 0.406], image_std: [0.229, 0.224, 0.225] };
const now = () => (globalThis.performance ? performance.now() : Date.now());

async function session(ort, src, ep, extra = {}) {
  const data = typeof src === 'string' ? src : (src instanceof ArrayBuffer ? new Uint8Array(src) : src);
  return ort.InferenceSession.create(data, { executionProviders: [ep], graphOptimizationLevel: 'all', logSeverityLevel: 3, ...extra });
}

export async function createReader({ ort, models, weights, options = {} }) {
  if (!ort || !models || !weights) throw new Error('createReader needs { ort, models, weights }');
  const opt = { newForms: false, split: true, crnnBatch: 32, encBatch: 4, decBatch: 16, gpuEP: 'webgpu', crnnEP: 'wasm', ...options };
  const proc = { ...E10_DEFAULT, ...((models.processor && (models.processor.image_processor || models.processor)) || {}) };
  const TW = proc.size.width, TH = proc.size.height;
  const tok = new Tokenizer(models.tokenizer);
  const logic = new FrameLogic(models.crnnChars, tok, weights, { newForms: opt.newForms, split: opt.split });
  const C = models.crnnChars.length;
  // one big model at a time: the CTC reader first (small), then the encoder, then the decoder
  const crnn = await session(ort, models.crnn, opt.crnnEP);
  const enc = models.encoder ? await session(ort, models.encoder, opt.gpuEP) : null;
  const dec = models.decoder ? await session(ort, models.decoder, opt.gpuEP) : null;

  // search.crnn_pass: lines sorted by width, batches padded to the widest, the exact batched graph (masked
  // convolutions, LSTM with sequence lengths) -> per line T x C log-probabilities minus each frame's maximum.
  async function ctc(lines) {
    const L = lines.length;
    const order = [...Array(L).keys()].sort((a, b) => lines[a].width - lines[b].width);   // stable, as Python's sorted
    const out = new Array(L), lens = new Array(L);
    for (let b0 = 0; b0 < L; b0 += opt.crnnBatch) {
      const ch = order.slice(b0, b0 + opt.crnnBatch);
      const W = Math.max(...ch.map(i => lines[i].width));
      const x = new Float32Array(ch.length * 128 * W);
      ch.forEach((i, j) => crnnNormalize(lines[i], x, j * 128 * W, W));
      const widths = BigInt64Array.from(ch.map(i => BigInt(lines[i].width)));
      const r = await crnn.run({ x: new ort.Tensor('float32', x, [ch.length, 1, 128, W]), widths: new ort.Tensor('int64', widths, [ch.length]) });
      const lp = r.logp, [T, B, CC] = lp.dims, d = lp.data;
      if (CC !== C) throw new Error(`CTC reader has ${CC} classes, the character table ${C}`);
      ch.forEach((i, j) => {
        const n = Math.max(1, ((lines[i].width >> 1) >> 1) >> 1);
        const z = new Float32Array(n * C);
        for (let t = 0; t < n; t++) {
          const s = (t * B + j) * C;
          let m = -Infinity;
          for (let c = 0; c < C; c++) if (d[s + c] > m) m = d[s + c];
          for (let c = 0; c < C; c++) z[t * C + c] = Math.fround(d[s + c] - m);
        }
        out[i] = z; lens[i] = n;
      });
      lp.dispose?.();
    }
    return { lps: out, lens };
  }

  // Engine.encode: the e10 image processor and the encoder, a few lines per run -> per image T x 1024 states.
  async function encode(ims) {
    const n1 = TW * TH * 3, states = [];
    let tImg = 0, tEnc = 0, T = 0, D = 0;
    for (let b0 = 0; b0 < ims.length; b0 += opt.encBatch) {
      const ch = ims.slice(b0, b0 + opt.encBatch);
      const t0 = now();
      const px = new Float32Array(ch.length * n1);
      ch.forEach((im, j) => e10Normalize(e10Resize(im, TW, TH), proc.image_mean, proc.image_std, px, j * n1));
      const t1 = now();
      const r = await enc.run({ pixel_values: new ort.Tensor('float32', px, [ch.length, 3, TH, TW]) });
      const h = r.last_hidden_state;
      [, T, D] = h.dims;
      const data = h.data;
      for (let j = 0; j < ch.length; j++) states.push(data.slice(j * T * D, (j + 1) * T * D));
      h.dispose?.();
      tImg += t1 - t0; tEnc += now() - t1;
    }
    return { states, T, D, tImg, tEnc };
  }

  // Engine.score: per candidate the sum of log p(token) over the tokens that overlap the surname characters.
  async function score(E, items) {
    const res = new Array(items.length).fill(0);
    const order = [...items.keys()].sort((a, b) => [...items[a].text].length - [...items[b].text].length);
    for (let b0 = 0; b0 < order.length; b0 += opt.decBatch) {
      const idx = order.slice(b0, b0 + opt.decBatch);
      const bt = tok.encodeBatch(idx.map(i => items[i].text));
      // pad the length to a multiple of 8 (fewer distinct shapes for the GPU); the decoder is causal and the
      // padding is at the end, so the scored positions do not see it
      const L = Math.ceil(bt.L / 8) * 8, B = idx.length;
      const di = new BigInt64Array(B * L), lb = new BigInt64Array(B * L);
      const hs = new Float32Array(B * E.T * E.D);
      const sel = [];
      idx.forEach((i, r) => {
        const ids = bt.ids[r], mask = bt.mask[r], offs = bt.offsets[r], it = items[i];
        di[r * L] = 1n;   // decoder_start_token_id; pad_token_id is 0
        for (let p = 0; p < bt.L; p++) {
          const lab = mask[p] ? ids[p] : 0;          // -100 in Python, clamped to 0 by the graph's caller
          lb[r * L + p] = BigInt(lab);
          if (p + 1 < L) di[r * L + p + 1] = BigInt(mask[p] ? ids[p] : 0);
        }
        const s = [];
        for (let p = 0; p < bt.L; p++) {
          const [o0, o1] = offs[p];
          if (mask[p] && o1 > o0 && !(o1 <= it.c0 || o0 >= it.c1)) s.push(p);
        }
        sel.push(s);
        hs.set(E.states[it.img], r * E.T * E.D);
      });
      const out = await dec.run({
        encoder_hidden_states: new ort.Tensor('float32', hs, [B, E.T, E.D]),
        decoder_input_ids: new ort.Tensor('int64', di, [B, L]),
        labels: new ort.Tensor('int64', lb, [B, L]),
      });
      const tl = out.token_logp.data;
      idx.forEach((i, r) => { let s = 0; for (const p of sel[r]) s = Math.fround(s + tl[r * L + p]); res[i] = s; });
      out.token_logp.dispose?.();
    }
    return res;
  }

  function prepare(frame) {
    const pages = new Map(), lines = [], meta = [];
    for (const p of frame.panels) {
      const img = gray(p.image.width, p.image.height, p.image.data);
      pages.set(p.name, img);
      for (const ln of p.lines) {
        const bb = (Array.isArray(ln) ? ln : ln.bbox).map(v => Math.trunc(v));
        const r = crnnLine(img, bb);
        if (!r) continue;
        lines.push(r.image);
        meta.push({ image: p.name, bbox: bb, sx: r.sx });
      }
    }
    return { pages, lines, meta };
  }

  const sortedSns = surnames => [...new Set(surnames.map(nrm).filter(s => s.length))].sort();

  const reader = {
    thresholds: { t5: logic.thr5, t2: logic.thr2 },
    lastTimes: null,
    logic,

    async ctcFrame(frame) {
      const t0 = now();
      const { pages, lines, meta } = prepare(frame);
      const t1 = now();
      const name = frame.frame ?? frameOf(frame.panels[0]?.name ?? '');
      if (!lines.length) return { frame: name, pages, meta, lps: [], lens: [], times: { image: t1 - t0, ctc: 0 } };
      const { lps, lens } = await ctc(lines);
      return { frame: name, pages, meta, lps, lens, times: { image: t1 - t0, ctc: now() - t1 } };
    },

    async finishFrame(state, surnames) {
      const sns = sortedSns(surnames);
      const times = { ...state.times, keyword: 0, e10_image: 0, e10_encoder: 0, e10_decoder: 0 };
      if (!state.lps.length) return { frame: state.frame, n_lines: 0, q: {} };
      const t0 = now();
      const plan = logic.plan(state.lps, state.lens, state.meta, sns);
      const t1 = now();
      const ims = plan.images.map(im => {
        if (im.kind === 'line') { const m = state.meta[im.li]; return e10Crop(state.pages.get(m.image), m.bbox, TW, TH); }
        const mi = state.meta[im.i], mj = state.meta[im.j];
        return stitched(state.pages.get(mi.image), state.pages.get(mj.image), mi.bbox, mj.bbox, im.xEnd, TW, TH);
      });
      const t2 = now();
      let llr = [];
      if (plan.items.length) {
        const E = await encode(ims);
        const t3 = now();
        llr = await score(E, plan.items);
        times.e10_image = (t2 - t1) + E.tImg; times.e10_encoder = E.tEnc; times.e10_decoder = now() - t3;
      }
      const q = logic.scoreRows(plan, llr);
      times.keyword = t1 - t0;
      times.total = Object.values(times).reduce((s, x) => s + x, 0);
      reader.lastTimes = times;
      reader.last = { items: plan.items, llr };   // for tests: the e10 candidates of the last frame and their LLRs
      return { frame: state.frame, n_lines: state.lps.length, q };
    },

    async readFrame(frame) {
      if (!enc || !dec) throw new Error('this reader has no e10 models: use ctcFrame only');
      return reader.finishFrame(await reader.ctcFrame(frame), frame.surnames ?? []);
    },

    async dispose() {
      for (const s of [crnn, enc, dec]) if (s) await s.release();
    },
  };
  return reader;
}
