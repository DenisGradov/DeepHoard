// Image work of the v3 search, repeated pixel for pixel. Images are 8-bit grayscale: { width, height, data }.
//
// Two resamplers are needed, because the Python uses two:
//  * Pillow's Image.resize (the CTC reader's LANCZOS resize to height 128, the bicubic resizes inside
//    v3core.stitched and engine.crop): fixed-point weights with 22 fraction bits, horizontal pass first, the
//    intermediate rows rounded to 8 bits (libImaging/Resample.c);
//  * the e10 image processor. In the program's transformers (5.x) BitImageProcessor is the torchvision backend, not
//    Pillow: the 8-bit RGB crop goes through torch's antialiased bicubic for uint8 on the CPU (int16 weights with a
//    per-axis precision, horizontal pass first, rounded to 8 bits), then (x - 255 mean) / (255 std) in float32.
// The canvas is never used for resizing: its filters differ from both.

export const gray = (width, height, data) => ({ width, height, data: data ?? new Uint8Array(width * height) });

// PIL Image.crop: the parts of the box outside the image are filled with 0.
export function crop(img, x0, y0, x1, y1) {
  const w = x1 - x0, h = y1 - y0, out = gray(w, h);
  const sx0 = Math.max(0, x0), sy0 = Math.max(0, y0), sx1 = Math.min(img.width, x1), sy1 = Math.min(img.height, y1);
  for (let y = sy0; y < sy1; y++) {
    out.data.set(img.data.subarray(y * img.width + sx0, y * img.width + sx1), (y - y0) * w + (sx0 - x0));
  }
  return out;
}

export function paste(dst, src, x, y) {
  for (let r = 0; r < src.height; r++) {
    const ty = y + r;
    if (ty < 0 || ty >= dst.height) continue;
    const a = Math.max(0, -x), b = Math.min(src.width, dst.width - x);
    if (b > a) dst.data.set(src.data.subarray(r * src.width + a, r * src.width + b), ty * dst.width + x + a);
  }
}

// ---------------------------------------------------------------- filters

const pilBicubic = x => {
  const a = -0.5;
  if (x < 0) x = -x;
  if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
  if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
  return 0;
};
const sinc = x => { if (x === 0) return 1; x *= Math.PI; return Math.sin(x) / x; };
const pilLanczos = x => (-3 <= x && x < 3) ? sinc(x) * sinc(x / 3) : 0;
// torch aten UpSampleKernel aa_filter for bicubic (a = -0.5, written as cubic_convolution1 / 2)
const torchCubic = x => {
  const A = -0.5;
  x = Math.abs(x);
  if (x < 1) return ((A + 2) * x - (A + 3)) * x * x + 1;
  if (x < 2) return ((A * x - 5 * A) * x + 8 * A) * x - 4 * A;
  return 0;
};
const FILTERS = { lanczos: [pilLanczos, 3], bicubic: [pilBicubic, 2] };

// Float weights of one axis (Pillow precompute_coeffs = torch _compute_indices_min_size_weights_aa).
function coeffs(inSize, outSize, filter, support0) {
  const scale = inSize / outSize;
  const filterscale = Math.max(1, scale);
  const support = support0 * filterscale;
  const ss = 1 / filterscale;
  const bounds = new Int32Array(outSize * 2), ks = [];
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    let xmin = Math.trunc(center - support + 0.5); if (xmin < 0) xmin = 0;
    let xmax = Math.trunc(center + support + 0.5); if (xmax > inSize) xmax = inSize;
    xmax -= xmin;
    const k = new Float64Array(xmax);
    let ww = 0;
    for (let x = 0; x < xmax; x++) { const w = filter((x + xmin - center + 0.5) * ss); k[x] = w; ww += w; }
    if (ww !== 0) for (let x = 0; x < xmax; x++) k[x] /= ww;
    bounds[xx * 2] = xmin; bounds[xx * 2 + 1] = xmax; ks.push(k);
  }
  return { bounds, ks };
}

// Pillow normalize_coeffs_8bpc: 22 fraction bits.
function intPil(ks) {
  const P = 1 << 22;
  return { prec: 22, ks: ks.map(k => Int32Array.from(k, v => v < 0 ? Math.trunc(-0.5 + v * P) : Math.trunc(0.5 + v * P))) };
}

// torch _compute_index_ranges_int16_weights: the largest precision that keeps the largest weight in int16.
function intTorch(ks) {
  let wmax = 0;
  for (const k of ks) for (const v of k) if (v > wmax) wmax = v;
  let prec = 0;
  for (prec = 0; prec < 22; ++prec) {
    const next = Math.trunc(0.5 + wmax * (1 << (prec + 1)));
    if (next >= (1 << 15)) break;
  }
  const P = 1 << prec;
  return { prec, ks: ks.map(k => Int32Array.from(k, v => { const x = v * P; return x < 0 ? Math.trunc(x - 0.5) : Math.trunc(x + 0.5); })) };
}

// Both libraries round a pass the same way: start at half, sum pixel * weight, shift right, clamp to 0..255.
function passH(src, outW, bounds, ks, prec, y0 = 0, y1 = src.height) {
  const out = gray(outW, y1 - y0), half = 2 ** (prec - 1), P = 2 ** prec, sw = src.width, s = src.data;
  for (let y = y0; y < y1; y++) {
    const row = y * sw, o = (y - y0) * outW;
    for (let xx = 0; xx < outW; xx++) {
      const xmin = bounds[xx * 2], n = bounds[xx * 2 + 1], k = ks[xx];
      let acc = half;
      for (let x = 0; x < n; x++) acc += s[row + xmin + x] * k[x];
      const v = Math.floor(acc / P);
      out.data[o + xx] = v < 0 ? 0 : v > 255 ? 255 : v;
    }
  }
  return out;
}

function passV(src, outH, bounds, ks, prec, shift = 0) {
  const w = src.width, out = gray(w, outH), half = 2 ** (prec - 1), P = 2 ** prec, s = src.data;
  for (let yy = 0; yy < outH; yy++) {
    const ymin = bounds[yy * 2] - shift, n = bounds[yy * 2 + 1], k = ks[yy];
    for (let x = 0; x < w; x++) {
      let acc = half;
      for (let y = 0; y < n; y++) acc += s[(ymin + y) * w + x] * k[y];
      const v = Math.floor(acc / P);
      out.data[yy * w + x] = v < 0 ? 0 : v > 255 ? 255 : v;
    }
  }
  return out;
}

// Pillow Image.resize((outW, outH), filter) of an "L" image (ImagingResampleInner): the horizontal pass only covers
// the rows the vertical pass reads.
export function resizePil(img, outW, outH, filter = 'bicubic') {
  if (outW === img.width && outH === img.height) return gray(outW, outH, img.data.slice());
  const [fn, sup] = FILTERS[filter];
  const needH = outW !== img.width, needV = outH !== img.height;
  const ch = coeffs(img.width, outW, fn, sup), cv = coeffs(img.height, outH, fn, sup);
  const kh = intPil(ch.ks), kv = intPil(cv.ks);
  // Pillow (13) runs the vertical pass first when the height shrinks by more than twice the width reduction.
  const dy = img.height - outH, dx = img.width - outW;
  if (dy > 0 && dy > dx * 2) {
    let cur = passV(img, outH, cv.bounds, kv.ks, 22, 0);
    if (needH) cur = passH(cur, outW, ch.bounds, kh.ks, 22);
    return cur;
  }
  let cur = img, shift = 0;
  if (needH) {
    const yFirst = cv.bounds[0], yLast = cv.bounds[outH * 2 - 2] + cv.bounds[outH * 2 - 1];
    cur = passH(img, outW, ch.bounds, kh.ks, 22, yFirst, yLast);
    shift = yFirst;
  }
  if (needV) cur = passV(cur, outH, cv.bounds, kv.ks, 22, shift);
  return cur;
}

// torch interpolate(mode='bicubic', antialias=True) of a uint8 image on the CPU (the e10 image processor).
export function resizeTorchAA(img, outW, outH) {
  if (outW === img.width && outH === img.height) return gray(outW, outH, img.data.slice());
  let cur = img;
  if (outW !== img.width) {
    const c = coeffs(img.width, outW, torchCubic, 2), q = intTorch(c.ks);
    cur = passH(cur, outW, c.bounds, q.ks, q.prec);
  }
  if (outH !== img.height) {
    const c = coeffs(img.height, outH, torchCubic, 2), q = intTorch(c.ks);
    cur = passV(cur, outH, c.bounds, q.ks, q.prec);
  }
  return cur;
}

// Pillow im.resize((1, 1)).getpixel((0, 0)): the background value of engine.crop and v3core.stitched.
export const meanPixel = img => resizePil(img, 1, 1, 'bicubic').data[0];

// ---------------------------------------------------------------- the crops of the search

// search.prepare: the CTC reader's input of one line, or null for a box the program skips.
// -> { image (128 px high), sx: crop width / resized width }
export function crnnLine(page, bbox) {
  const [x0, y0, x1, y1] = bbox;
  if (x1 - x0 < 60 || y1 - y0 < 4) return null;
  const c = crop(page, Math.max(0, x0 - 8), Math.max(0, y0 - 8), x1 + 8, y1 + 8);
  const w = Math.max(16, Math.trunc(128 * c.width / c.height));
  const im = resizePil(c, w, 128, 'lanczos');
  return { image: im, sx: c.width / im.width };
}

// (x / 255 - 0.5) / 0.5 in float32, as numpy does it, into dst at offset with row stride (padded batches).
export function crnnNormalize(im, dst, offset, stride) {
  const f = Math.fround;
  for (let y = 0; y < im.height; y++) {
    for (let x = 0; x < im.width; x++) {
      dst[offset + y * stride + x] = f(f(f(im.data[y * im.width + x] / 255) - 0.5) / 0.5);
    }
  }
}

// engine.crop: the line with an 8 px margin, padded on the right with the background to the e10 aspect ratio.
export function e10Crop(page, bbox, tw, th) {
  const [x0, y0, x1, y1] = bbox;
  let im = crop(page, Math.max(0, x0 - 8), Math.max(0, y0 - 8), x1 + 8, y1 + 8);
  if (im.width / Math.max(1, im.height) < tw / th) {
    const c = gray(Math.trunc(im.height * tw / th), im.height);
    c.data.fill(meanPixel(im));
    paste(c, im, 0, 0);
    im = c;
  }
  return im;
}

// v3core.stitched: line i and the head of line j (up to the end of the suffix) glued side by side.
export function stitched(pageI, pageJ, bboxI, bboxJ, xEndJ, tw, th) {
  const [x0, y0, x1, y1] = bboxI;
  const a = crop(pageI, Math.max(0, x0 - 8), Math.max(0, y0 - 8), x1 + 8, y1 + 8);
  const [bx0, by0, bx1, by1] = bboxJ;
  let b = crop(pageJ, Math.max(0, bx0 - 8), Math.max(0, by0 - 8), Math.trunc(Math.max(bx0 + 20, Math.min(bx1 + 8, xEndJ + 10))), by1 + 8);
  b = resizePil(b, Math.max(4, Math.trunc(b.width * a.height / Math.max(1, b.height))), a.height, 'bicubic');
  const bg = meanPixel(a);
  let im = gray(a.width + b.width, a.height);
  im.data.fill(bg);
  paste(im, a, 0, 0);
  paste(im, b, a.width, 0);
  if (im.width / im.height < tw / th) {
    const c = gray(Math.trunc(im.height * tw / th), im.height);
    c.data.fill(bg);
    paste(c, im, 0, 0);
    im = c;
  }
  return im;
}

// The e10 image processor on a grayscale crop (converted to RGB: three equal channels) -> resized 8-bit image.
export const e10Resize = (im, tw, th) => resizeTorchAA(im, tw, th);

// Rescale and normalise as torchvision does with the fused mean / std (float32 at every step), into dst
// (3 x th x tw, channel first) at offset.
export function e10Normalize(r, mean, std, dst, offset = 0) {
  const f = Math.fround, n = r.width * r.height;
  for (let c = 0; c < 3; c++) {
    const m = f(f(mean[c]) * f(1 / 0.00392156862745098)), s = f(f(std[c]) * f(1 / 0.00392156862745098));
    const o = offset + c * n;
    for (let i = 0; i < n; i++) dst[o + i] = f(f(r.data[i] - m) / s);
  }
}
