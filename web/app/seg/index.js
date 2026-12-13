// Line segmentation of the web version: a decoded film frame -> panels -> text-line boxes.
// Repeats deephoard/panels.py (make_frame) and deephoard/segment_rfdetr.py (nafrec predict_masks +
// masks_to_polygons) so that the boxes can be compared with the program's boxes.jsonl line by line.
// Plain ES module, no DOM: works in a Web Worker (OffscreenCanvas is used only to read pixels out of an ImageBitmap
// and for the optional JPEG round trip).
//
// Interface
// ---------
//   import { createSegmenter, decodeGray } from './seg/index.js';
//
//   const seg = await createSegmenter({
//     ort,                     // the onnxruntime-web module (e.g. import * as ort from '.../ort.webgpu.min.mjs');
//                              // the caller sets ort.env (wasmPaths, ...) before
//     model,                   // rfdetr_fp16.onnx (or _fp32): URL string, ArrayBuffer or Uint8Array
//     executionProviders,      // optional, default ['webgpu']
//     conf,                    // optional, default 0.15 (segment_rfdetr.py --conf)
//     maxSize,                 // optional, default 768 (segment_rfdetr.py --max-size)
//   });
//
//   await seg.panels(frame, { sides = 'auto', jpeg = false }) -> Panel[]
//     frame: ImageBitmap | OffscreenCanvas | ImageData | {width, height, data, channels: 1 | 3 | 4}
//            (a Gray from decodeGray is fine too). The frame is turned into gray, CLAHE'd and cut as panels.py does.
//     sides: 'auto' (one whole page F when h > 1.1 * w, else halves L and R), or e.g. ['L', 'R'], ['F'].
//     jpeg:  false, or a quality (0.82 = the program's 82): passes every panel through the browser's JPEG encoder
//            and decoder, as the program writes the panel to a JPEG file and the search reads that file back.
//     Panel = { side: 'L' | 'R' | 'F', width: 1600, height, data: Uint8Array (gray, row-major), x0 }
//            (x0 = first column of the panel in the frame, before the resize).
//
//   await seg.lines(panel) -> Line[]
//     panel: a Panel, a Gray, or anything panels() accepts as a frame (a decoded panel JPEG, for instance).
//     Line = { bbox: [x0, y0, x1, y1] (integers, panel pixels), conf } sorted by (y0 + y1, x0): the rows
//            segment_rfdetr.py writes as {"image": name, "lines": [...]}.
//     seg.timing after each call: { pre, model, readback, post, masks } (milliseconds, masks = how many line masks
//     were read back).
//
//   await decodeGray(blob | ArrayBuffer | Uint8Array) -> Gray = { width, height, data: Uint8Array }
//     decodes an image file without colour management.
//
//   await seg.dispose()   releases the ONNX session.
//
// One segmenter runs one model call at a time; lines() calls are serialised internally.

import { makePanels, toGray } from './panels.js';
import { modelInput, selectDetections } from './rfdetr.js';
import { masksToLines, upsampleMask } from './polygons.js';

export { makePanels, toGray } from './panels.js';
export { masksToLines } from './polygons.js';

const now = () => performance.now();

export async function decodeGray(src) {
  const blob = src instanceof Blob ? src : new Blob([src]);
  const bmp = await createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
  try { return toGray(bmp); } finally { bmp.close(); }
}

// gray -> JPEG of the given quality in the browser -> gray again
async function jpegRoundTrip(p, quality) {
  const cv = new OffscreenCanvas(p.width, p.height);
  const ctx = cv.getContext('2d');
  const img = ctx.createImageData(p.width, p.height);
  const d = img.data;
  for (let i = 0, j = 0; i < p.data.length; i++, j += 4) { d[j] = d[j + 1] = d[j + 2] = p.data[i]; d[j + 3] = 255; }
  ctx.putImageData(img, 0, 0);
  const blob = await cv.convertToBlob({ type: 'image/jpeg', quality });
  const g = await decodeGray(blob);
  return { ...p, data: g.data };
}

export async function createSegmenter({ ort, model, executionProviders = ['webgpu'], conf = 0.15, maxSize = 768 } = {}) {
  if (!ort || !model) throw new Error('createSegmenter needs { ort, model }');
  const onGpu = executionProviders.some(e => (e.name || e) === 'webgpu');
  // severity 3: errors only (the graph optimiser's notes about CPU constant folding are expected)
  const opt = { executionProviders, graphOptimizationLevel: 'all', logSeverityLevel: 3 };
  // the masks (44 MB per panel) stay on the card; only the line masks that pass are copied out
  if (onGpu) opt.preferredOutputLocation = { masks: 'gpu-buffer', dets: 'gpu-buffer', labels: 'cpu' };
  const session = await ort.InferenceSession.create(model instanceof ArrayBuffer ? new Uint8Array(model) : model, opt);
  const device = onGpu ? await ort.env.webgpu.device : null;
  const shape = [768, 768];
  let queue = Promise.resolve();

  async function readMasks(t, picks, plane) {
    if (t.location === 'gpu-buffer' && device) {
      const bytes = plane * 4, n = picks.length;
      if (!n) return new Float32Array(0);
      const staging = device.createBuffer({ size: n * bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const enc = device.createCommandEncoder();
      picks.forEach((d, j) => enc.copyBufferToBuffer(t.gpuBuffer, d.query * bytes, staging, j * bytes, bytes));
      device.queue.submit([enc.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      const out = new Float32Array(staging.getMappedRange().slice(0));
      staging.unmap(); staging.destroy();
      return out;
    }
    const all = t.data || await t.getData();
    const out = new Float32Array(picks.length * plane);
    picks.forEach((d, j) => out.set(all.subarray(d.query * plane, (d.query + 1) * plane), j * plane));
    return out;
  }

  async function runLines(panel) {
    const gray = toGray(panel);
    const T = {};
    let t = now();
    const inp = modelInput(gray, maxSize, shape);
    T.pre = now() - t; t = now();
    const out = await session.run({ input: new ort.Tensor('float32', inp.data, inp.dims) });
    T.model = now() - t; t = now();
    let masks;
    const [, Q, C] = out.labels.dims, [, , mh, mw] = out.masks.dims;
    try {
      const logits = out.labels.data || await out.labels.getData();
      const picks = selectDetections(logits, Q, C, conf).filter(d => d.label >= 2);   // classes >= 2 are lines
      masks = { picks, data: await readMasks(out.masks, picks, mh * mw) };
    } finally {
      for (const k of Object.keys(out)) if (out[k].location === 'gpu-buffer') out[k].dispose();
    }
    T.readback = now() - t; t = now();
    const [th, tw] = inp.targetHW, plane = mh * mw;
    const list = masks.picks.map((d, j) => ({ mask: upsampleMask(masks.data, j * plane, mh, mw, th, tw), conf: d.score }));
    const lines = masksToLines(list, [th, tw], [gray.height, gray.width]);
    T.post = now() - t;
    T.masks = masks.picks.length;
    seg.timing = T;
    return lines;
  }

  const seg = {
    timing: null,
    session,
    async panels(frame, { sides = 'auto', jpeg = false } = {}) {
      const ps = makePanels(toGray(frame), sides);
      if (!jpeg) return ps;
      const q = jpeg === true ? 0.82 : jpeg;
      return Promise.all(ps.map(p => jpegRoundTrip(p, q)));
    },
    lines(panel) {
      const r = queue.then(() => runLines(panel));
      queue = r.catch(() => {});
      return r;
    },
    async dispose() { await queue; await session.release(); },
  };
  return seg;
}
