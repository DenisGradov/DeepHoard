// Parity test of web/app/seg, the browser side. Runs as a module Worker (so the segmenter is proven to work without
// a DOM); driven by test.html, which run.js opens in Chrome. All data comes from the fixture folder served at /fix/.
import * as ort from '/ort/ort.webgpu.min.mjs';
import { createSegmenter, decodeGray } from '/app/seg/index.js';
import { modelInput } from '/app/seg/rfdetr.js';

const now = () => performance.now();
const get = async url => { const r = await fetch(url); if (!r.ok) throw new Error(`${url}: ${r.status}`); return r; };

function diff(a, b) {
  if (a.width !== b.width || a.height !== b.height) return { size: `${a.width}x${a.height} vs ${b.width}x${b.height}` };
  let mx = 0, s = 0, n = 0;
  for (let i = 0; i < a.data.length; i++) { const d = Math.abs(a.data[i] - b.data[i]); if (d) { n++; s += d; if (d > mx) mx = d; } }
  return { max: mx, mean: s / a.data.length, changed: n / a.data.length };
}

async function main({ model, only }) {
  ort.env.wasm.wasmPaths = '/ort/';
  const man = await (await get('/fix/manifest.json')).json();
  const t0 = now();
  const seg = await createSegmenter({ ort, model: `/onnx/${model}` });
  const load = now() - t0;
  const frames = man.frames.filter(f => !only || only.includes(f.file));
  // warm-up: the first run compiles the shaders
  const warm = await decodeGray(await (await get(`/fix/panels_jpg/${frames[0].panels[0]}.jpg`)).blob());
  let t = now(); await seg.lines(warm); const first = now() - t;
  await seg.lines(warm);
  const res = { model, load_ms: load, first_lines_ms: first, frames: [] };
  for (const f of frames) {
    const blob = await (await get(`/fix/frames/${f.file}`)).blob();
    t = now();
    const bmp = await createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
    const decode = now() - t;
    t = now();
    const ps = await seg.panels(bmp);
    const panelsMs = now() - t;
    t = now();
    const psJ = await seg.panels(bmp, { jpeg: 0.82 });
    const panelsJpegMs = now() - t;
    bmp.close();
    const fr = { file: f.file, decode_ms: decode, panels_ms: panelsMs, panels_jpeg_ms: panelsJpegMs, panels: [] };
    for (let k = 0; k < f.panels.length; k++) {
      const name = f.panels[k];
      const js = ps[k], jsJ = psJ[k];
      const png = await decodeGray(await (await get(`/fix/panels_png/${name}.png`)).blob());
      const jpg = await decodeGray(await (await get(`/fix/panels_jpg/${name}.jpg`)).blob());
      const pre = await decodeGray(await (await get(`/fix/debug/${name}_pre.png`)).blob());
      const small = modelInput(jpg).small;
      const p = {
        name, side: js.side,
        px_js_vs_png: diff(js, png),           // the port of panels.py against cv2, before the JPEG step
        px_js_vs_jpg: diff(js, jpg),           // what the search reads in Python is the JPEG
        px_jsjpeg_vs_jpg: diff(jsJ, jpg),      // the browser's JPEG at quality 82 against cv2's
        px_png_vs_jpg: diff(png, jpg),         // the JPEG step itself, for scale
        pre768_vs_torch: diff({ width: pre.width, height: pre.height, data: small }, pre),
      };
      p.lines_on_py_jpg = await seg.lines(jpg); p.t_py_jpg = seg.timing;
      p.lines_on_js = await seg.lines(js); p.t_js = seg.timing;
      p.lines_on_js_jpeg = await seg.lines(jsJ); p.t_js_jpeg = seg.timing;
      fr.panels.push(p);
    }
    res.frames.push(fr);
    postMessage({ progress: f.file });
  }
  await seg.dispose();
  return res;
}

onmessage = async e => {
  try { postMessage({ done: await main(e.data) }); } catch (err) { postMessage({ error: String(err && (err.stack || err)) }); }
};
