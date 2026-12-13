// Image work against Python: the CTC reader's line images (crop + Pillow LANCZOS to height 128), the e10 crops and
// stitched images (crop, background, Pillow bicubic), the e10 processor's resize (torch antialiased bicubic, uint8)
// and its normalisation.
//   node web/tests/read/test_image.mjs
import fs from 'node:fs';
import path from 'node:path';
import { FX, STAGES, readJson, readU8, readF32, check, done } from './common.mjs';
import { gray, crnnLine, e10Crop, stitched, e10Resize, e10Normalize, crnnNormalize } from '../../app/read/image.js';

const TW = 1022, TH = 182;
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
const frames = readJson(path.join(FX, 'frames.json'));
let crnnLines = 0, crnnBad = 0, crnnPix = 0, crnnMax = 0, sxBad = 0;
let e10Img = 0, e10CropBad = 0, e10ResBad = 0, e10ResPix = 0, e10ResMax = 0, e10Tot = 0;
const tCrnn = [], tCrop = [], tRes = [];
for (const fr of frames) {
  const fid = fr.id.replace('/', '__');
  const st = readJson(path.join(STAGES, `${fid}.json`));
  const pages = new Map(fr.panels.map(p => [p.name, gray(p.width, p.height, readU8(path.join(FX, p.file)))]));
  // CTC reader inputs
  const u8 = readU8(path.join(STAGES, `${fid}.crnn_u8.bin`));
  let off = 0, li = 0;
  for (const p of fr.panels) {
    for (const bb of p.lines) {
      const t0 = performance.now();
      const r = crnnLine(pages.get(p.name), bb);
      tCrnn.push(performance.now() - t0);
      if (!r) continue;
      const w = st.crnn_widths[li];
      const ref = u8.subarray(off, off + 128 * w);
      off += 128 * w;
      crnnLines++;
      if (r.image.width !== w) { crnnBad++; li++; continue; }
      let nd = 0;
      for (let i = 0; i < ref.length; i++) { const d = Math.abs(ref[i] - r.image.data[i]); if (d) { nd++; if (d > crnnMax) crnnMax = d; } }
      if (nd) crnnBad++;
      crnnPix += nd;
      if (r.sx !== st.meta[li].sx) sxBad++;
      li++;
    }
  }
  // e10 images: one per line chosen as a single-line top (in surname order), then the stitched ones
  const need = [];
  for (const sn of Object.keys(st.spans)) {
    const sp = st.splits[sn];
    if (!(sp && sp[0] > st.spans[sn][0])) { const l = st.spans[sn][1]; if (!need.includes(l)) need.push(l); }
  }
  const ins = readU8(path.join(STAGES, `${fid}.e10_in.bin`)), res = readU8(path.join(STAGES, `${fid}.e10_u8.bin`));
  let o1 = 0, o2 = 0;
  const ims = [];
  for (const l of need) { const m = st.meta[l]; ims.push(() => e10Crop(pages.get(m.image), m.bbox, TW, TH)); }
  for (const [bi, bj, xe] of st.stitch_args) {
    const mi = st.meta.find(m => JSON.stringify(m.bbox) === JSON.stringify(bi)), mj = st.meta.find(m => JSON.stringify(m.bbox) === JSON.stringify(bj));
    ims.push(() => stitched(pages.get(mi.image), pages.get(mj.image), bi, bj, xe, TW, TH));
  }
  if (ims.length !== st.e10_sizes.length) { console.log('  image count differs', fr.id, ims.length, st.e10_sizes.length); e10CropBad++; continue; }
  ims.forEach((mk, k) => {
    const [w, h] = st.e10_sizes[k];
    const t0 = performance.now();
    const im = mk();
    const t1 = performance.now();
    const r = e10Resize(im, TW, TH);
    tCrop.push(t1 - t0); tRes.push(performance.now() - t1);
    e10Img++;
    const ref = ins.subarray(o1, o1 + w * h); o1 += w * h;
    const rr = res.subarray(o2, o2 + TW * TH); o2 += TW * TH;
    if (im.width !== w || im.height !== h || ref.some((v, i) => v !== im.data[i])) { e10CropBad++; console.log('  e10 input differs', fr.id, k, im.width, im.height, w, h); }
    let nd = 0;
    for (let i = 0; i < rr.length; i++) { const d = Math.abs(rr[i] - r.data[i]); if (d) { nd++; if (d > e10ResMax) e10ResMax = d; } }
    e10Tot += rr.length;
    if (nd) e10ResBad++;
    e10ResPix += nd;
  });
}
const mean = a => a.reduce((s, x) => s + x, 0) / a.length;
check(crnnBad === 0, `CTC reader line images: ${crnnLines - crnnBad}/${crnnLines} identical (${crnnPix} pixels differ, max ${crnnMax}); sx identical: ${sxBad === 0}`);
check(e10CropBad === 0, `e10 crops and stitched images (before the processor): ${e10Img - e10CropBad}/${e10Img} identical`);
check(e10ResBad === 0, `e10 processor resize: ${e10Img - e10ResBad}/${e10Img} images identical (${e10ResPix} of ${e10Tot} pixels differ, max ${e10ResMax})`);

// normalisation of the first image against the processor's float output
const f0 = frames[0].id.replace('/', '__');
const pxf = path.join(STAGES, `${f0}.e10_px0.f32`);
if (fs.existsSync(pxf)) {
  const ref = readF32(pxf);
  const r = gray(TW, TH, readU8(path.join(STAGES, `${f0}.e10_u8.bin`)).slice(0, TW * TH));
  const out = new Float32Array(3 * TW * TH);
  e10Normalize(r, MEAN, STD, out, 0);
  let md = 0; for (let i = 0; i < out.length; i++) md = Math.max(md, Math.abs(out[i] - ref[i]));
  check(md === 0, `e10 pixel values (rescale + normalise) of one image: max abs diff ${md}`);
}
// CTC normalisation is a one-liner; check it on one line against numpy's formula done in float32 here
{
  const im = gray(3, 1, Uint8Array.from([0, 128, 255]));
  const out = new Float32Array(3); crnnNormalize(im, out, 0, 3);
  check(out[0] === -1 && out[2] === 1 && out[1] === Math.fround(Math.fround(Math.fround(128 / 255) - 0.5) / 0.5), 'CTC reader normalisation in float32');
}
console.log(`time per line: CTC crop+resize ${mean(tCrnn).toFixed(2)} ms; e10 crop ${mean(tCrop).toFixed(2)} ms, e10 resize ${mean(tRes).toFixed(2)} ms (Node, one thread)`);
done();

// random-noise images of any size: Pillow LANCZOS / BICUBIC (both pass orders) and torch's uint8 antialiased bicubic
{
  const { resizePil, resizeTorchAA } = await import('../../app/read/image.js');
  const jf = path.join(path.dirname(STAGES), 'resample.json');
  if (fs.existsSync(jf)) {
    const cases = readJson(jf), blob = readU8(path.join(path.dirname(STAGES), 'resample.bin'));
    const bad = { lanczos: 0, bicubic: 0, torch: 0 }, n = { lanczos: 0, bicubic: 0, torch: 0 };
    for (const c of cases) {
      const im = gray(c.w, c.h, blob.subarray(c.in, c.in + c.w * c.h));
      const r = c.kind === 'torch' ? resizeTorchAA(im, c.ow, c.oh) : resizePil(im, c.ow, c.oh, c.kind);
      const ref = blob.subarray(c.out, c.out + c.ow * c.oh);
      n[c.kind]++;
      if (r.width !== c.ow || r.height !== c.oh || ref.some((v, i) => v !== r.data[i])) bad[c.kind]++;
    }
    for (const k of Object.keys(n)) check(bad[k] === 0, `random ${k} resizes: ${n[k] - bad[k]}/${n[k]} identical`);
    done();
  }
}
