// The search pipeline of the web version, for a Web Worker: an image file -> seg.panels -> seg.lines ->
// reader.readFrame -> the frame's row (as one line of the program's runs/<film>.jsonl) and small line crops.
//
//   const eng = await createEngine({ ort, store, manifest, set, onStep })
//   eng.thresholds                     // { t5, t2 } of the reader: possible >= t5, sure >= t2
//   const out = await eng.frame({ file, name, surnames, boxes })
//     boxes: optional { <panel name>: [[x0, y0, x1, y1], ...] }: line boxes to use instead of finding them (the parity
//     test gives the program's boxes.jsonl here, to tell the line finder's share of a difference from the reader's)
//     out = { row, geom: { fw, fh, panels: [{ name, side, x0, w, h }] }, lines: { <panel>: [bbox] }, crops: { <surname>: { blob, box } }, times }
//   await eng.dispose()
//
// Everything runs one step after the other: one onnxruntime-web instance runs one session at a time, and the
// segmenter and the reader share the same GPU device. The overlap of the WASM CTC pass of the next frame with the
// GPU work of this one is left out on purpose (correctness first; see web/app/README.md).

import { createSegmenter } from './seg/index.js';
import { createReader } from './read/index.js';

// the program reads its panels back from JPEG files of quality 82; the web version passes every panel through the
// browser's JPEG at the same quality, so the line finder and the reader see what the program's would
const PANEL_JPEG = 0.82;
const CROP_PAD = { x: 10, y: 8 };
const CROP_MAX_W = 1200;

const now = () => performance.now();

export async function createEngine({ ort, store, manifest, set, onStep = () => {} }) {
  const files = manifest.sets[set];
  if (!files) throw new Error(`no model set ${set}`);
  const json = async name => JSON.parse(new TextDecoder().decode(await store.read(name)));
  onStep('json');
  const [crnnChars, tokenizer, processor, weights] = await Promise.all(
    ['crnn_chars.json', 'tokenizer.json', 'processor_config.json', 'weights_v3.json'].map(json));
  // blob: URLs of the stored files: onnxruntime-web reads each one only when it opens that model
  const urls = [];
  const blob = async name => { const u = await store.blobUrl(name); urls.push(u); return u; };
  let seg, reader;
  try {
    onStep('seg');
    seg = await createSegmenter({ ort, model: await blob(files.seg) });
    onStep('reader');
    reader = await createReader({ ort, weights, models: { crnnChars, tokenizer, processor,
      crnn: await blob('crnn_exact_fp32.onnx'), encoder: await blob(files.encoder), decoder: await blob(files.decoder) } });
  } catch (e) {
    try { await seg?.dispose(); } catch { /* already broken */ }
    throw e;
  } finally {
    for (const u of urls) URL.revokeObjectURL(u);
  }

  async function crop(panel, q) {
    const [bx0, by0, bx1, by1] = q.bbox;
    const x0 = Math.max(0, bx0 - CROP_PAD.x), y0 = Math.max(0, by0 - CROP_PAD.y);
    const x1 = Math.min(panel.width, bx1 + CROP_PAD.x), y1 = Math.min(panel.height, by1 + CROP_PAD.y);
    const w = x1 - x0, h = y1 - y0;
    if (w <= 0 || h <= 0) return null;
    const s = Math.min(1, CROP_MAX_W / w);
    const src = new OffscreenCanvas(w, h);
    const img = src.getContext('2d').createImageData(w, h);
    const d = img.data;
    for (let y = 0; y < h; y++) {
      let i = (y0 + y) * panel.width + x0, j = y * w * 4;
      for (let x = 0; x < w; x++, i++, j += 4) { d[j] = d[j + 1] = d[j + 2] = panel.data[i]; d[j + 3] = 255; }
    }
    src.getContext('2d').putImageData(img, 0, 0);
    let cv = src;
    if (s < 1) {
      cv = new OffscreenCanvas(Math.round(w * s), Math.round(h * s));
      const c = cv.getContext('2d');
      c.imageSmoothingQuality = 'high';
      c.drawImage(src, 0, 0, cv.width, cv.height);
    }
    let blob = await cv.convertToBlob({ type: 'image/webp', quality: 0.82 });
    if (blob.type !== 'image/webp') blob = await cv.convertToBlob({ type: 'image/jpeg', quality: 0.85 });
    return { blob, box: [x0, y0, x1, y1] };
  }

  const eng = {
    thresholds: reader.thresholds,
    adapter: null,

    async frame({ file, name, surnames, boxes = null }) {
      const T = {}, t0 = now();
      let t = t0;
      const bmp = await createImageBitmap(file, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
      const fw = bmp.width, fh = bmp.height;
      T.decode = now() - t; t = now();
      let ps;
      try { ps = await seg.panels(bmp, { jpeg: PANEL_JPEG }); } finally { bmp.close(); }
      T.panels = now() - t; t = now();
      const stem = name.replace(/^.*\//, '').replace(/\.[^.]+$/, '');
      const panels = [];
      for (const p of ps) {
        const pn = `${stem}_${p.side}.jpg`;
        panels.push({ name: pn, image: p, lines: boxes ? (boxes[pn] || []).map(bbox => ({ bbox })) : await seg.lines(p) });
      }
      T.lines = now() - t; t = now();
      const row = await reader.readFrame({ frame: stem, panels, surnames });
      T.read = now() - t; t = now();
      const crops = {};
      for (const [sn, q] of Object.entries(row.q)) {
        if (!(q.score >= reader.thresholds.t5)) continue;        // weak pages keep no picture: the store stays small
        const p = panels.find(x => x.name === q.image);
        if (p) crops[sn] = await crop(p.image, q);
      }
      T.crops = now() - t;
      T.total = now() - t0;
      T.reader = reader.lastTimes;
      return {
        row,
        geom: { fw, fh, panels: panels.map(p => ({ name: p.name, side: p.image.side, x0: p.image.x0, w: p.image.width, h: p.image.height })) },
        lines: Object.fromEntries(panels.map(p => [p.name, p.lines.map(l => l.bbox)])),
        crops,
        times: T,
      };
    },

    async dispose() { await seg.dispose(); await reader.dispose(); },
  };
  return eng;
}
