// A film frame -> the panels the search reads, as deephoard/panels.py makes them with OpenCV:
// grayscale, CLAHE 2.5 / 8x8 on the whole frame, overlap int(0.045 * w), halves L / R (or the whole page F when
// h > 1.1 * w), resize to width 1600 (INTER_AREA shrinking, INTER_CUBIC enlarging).
// The OpenCV routines are ported step by step, with float32 arithmetic where OpenCV uses float, so that the pixels
// come out equal or within 1 of cv2's; the parity test measures the rest.

export const SINGLE_RATIO = 1.1;  // a frame taller than this times its width is one page
export const PANEL_WIDTH = 1600;

const f32 = Math.fround;

// cvRound: round half to even (lrint in the default rounding mode)
export function rint(v) {
  const r = Math.round(v);
  return (r - v === 0.5 && (r & 1)) ? r - 1 : r;
}

const clamp8 = v => (v < 0 ? 0 : v > 255 ? 255 : v);

// Anything decoded -> {width, height, data: Uint8Array gray}. RGB is turned into gray with cv2.cvtColor's fixed
// point weights (0.299, 0.587, 0.114 in 14 bits). Note: cv2.imdecode(IMREAD_GRAYSCALE) of a colour JPEG takes the
// decoder's luma directly, which can differ from this by 1; a grayscale JPEG decodes to R = G = B and gives the
// same values.
export function toGray(img) {
  if (img && img.data && (img.channels === 1 || img.data.length === img.width * img.height)) {
    return { width: img.width, height: img.height, data: img.data instanceof Uint8Array ? img.data : new Uint8Array(img.data) };
  }
  let w, h, rgba;
  if (img && img.data && img.width) {          // ImageData or {width, height, data, channels: 3 | 4}
    w = img.width; h = img.height; rgba = img.data;
    const cn = img.channels || Math.round(rgba.length / (w * h));
    if (cn === 3) {
      const out = new Uint8Array(w * h);
      for (let i = 0, j = 0; i < out.length; i++, j += 3) out[i] = (rgba[j] * 4899 + rgba[j + 1] * 9617 + rgba[j + 2] * 1868 + 8192) >> 14;
      return { width: w, height: h, data: out };
    }
  } else {                                      // ImageBitmap, OffscreenCanvas, VideoFrame: draw and read back
    w = img.width; h = img.height;
    const cv = new OffscreenCanvas(w, h);
    const ctx = cv.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(img, 0, 0);
    rgba = ctx.getImageData(0, 0, w, h, { colorSpace: 'srgb' }).data;
  }
  const out = new Uint8Array(w * h);
  for (let i = 0, j = 0; i < out.length; i++, j += 4) out[i] = (rgba[j] * 4899 + rgba[j + 1] * 9617 + rgba[j + 2] * 1868 + 8192) >> 14;
  return { width: w, height: h, data: out };
}

// cv::createCLAHE(clipLimit, (tx, ty)).apply() for 8-bit images (modules/imgproc/src/clahe.cpp): histograms of tiles
// of an image padded (BORDER_REFLECT_101) to a multiple of the grid, clip with the batch + residual-step
// redistribution, LUT = cumulative * (255 / tileArea) rounded, bilinear blend of the four nearest tile LUTs in float.
export function clahe(src, w, h, clipLimit = 2.5, tx = 8, ty = 8) {
  let lw = w, lh = h, lsrc = src;
  if (w % tx !== 0 || h % ty !== 0) {
    // cv::copyMakeBorder(src, ext, 0, ty - h % ty, 0, tx - w % tx, BORDER_REFLECT_101): note that a side already
    // divisible is still padded by a whole tile (tx - 0)
    lw = w + tx - (w % tx); lh = h + ty - (h % ty);
    lsrc = new Uint8Array(lw * lh);
    const r101 = (i, n) => (i < n ? i : 2 * n - 2 - i);
    for (let y = 0; y < lh; y++) {
      const sy = r101(y, h) * w, o = y * lw;
      for (let x = 0; x < w; x++) lsrc[o + x] = src[sy + x];
      for (let x = w; x < lw; x++) lsrc[o + x] = src[sy + r101(x, w)];
    }
  }
  const tw = lw / tx, th = lh / ty, area = tw * th;
  const clip = Math.max(Math.trunc(clipLimit * area / 256), 1);
  const lutScale = f32(255 / area);
  const lut = new Uint8Array(tx * ty * 256);
  const hist = new Int32Array(256);
  for (let j = 0; j < ty; j++) {
    for (let i = 0; i < tx; i++) {
      hist.fill(0);
      for (let y = j * th; y < (j + 1) * th; y++) {
        const o = y * lw + i * tw;
        for (let x = 0; x < tw; x++) hist[lsrc[o + x]]++;
      }
      let clipped = 0;
      for (let k = 0; k < 256; k++) if (hist[k] > clip) { clipped += hist[k] - clip; hist[k] = clip; }
      const batch = Math.trunc(clipped / 256);
      let residual = clipped - batch * 256;
      for (let k = 0; k < 256; k++) hist[k] += batch;
      if (residual !== 0) {
        const step = Math.max(Math.trunc(256 / residual), 1);
        for (let k = 0; k < 256 && residual > 0; k += step, residual--) hist[k]++;
      }
      const L = (j * tx + i) * 256;
      let sum = 0;
      for (let k = 0; k < 256; k++) { sum += hist[k]; lut[L + k] = clamp8(rint(f32(sum * lutScale))); }
    }
  }
  // CLAHE_Interpolation_Body: float weights, saturate_cast on the blend
  const invTw = f32(1 / tw), invTh = f32(1 / th);
  const ind1 = new Int32Array(w), ind2 = new Int32Array(w), xa = new Float32Array(w), xa1 = new Float32Array(w);
  for (let x = 0; x < w; x++) {
    const txf = f32(f32(x * invTw) - 0.5);
    let t1 = Math.floor(txf), t2 = t1 + 1;
    xa[x] = f32(txf - t1); xa1[x] = f32(1 - xa[x]);
    t1 = Math.max(t1, 0); t2 = Math.min(t2, tx - 1);
    ind1[x] = t1 * 256; ind2[x] = t2 * 256;
  }
  const dst = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const tyf = f32(f32(y * invTh) - 0.5);
    let t1 = Math.floor(tyf), t2 = t1 + 1;
    const ya = f32(tyf - t1), ya1 = f32(1 - ya);
    t1 = Math.max(t1, 0); t2 = Math.min(t2, ty - 1);
    const p1 = t1 * tx * 256, p2 = t2 * tx * 256, o = y * w;
    for (let x = 0; x < w; x++) {
      const v = src[o + x], a = p1 + ind1[x] + v, b = p1 + ind2[x] + v, c = p2 + ind1[x] + v, d = p2 + ind2[x] + v;
      const top = f32(f32(f32(lut[a] * xa1[x]) + f32(lut[b] * xa[x])) * ya1);
      const bot = f32(f32(f32(lut[c] * xa1[x]) + f32(lut[d] * xa[x])) * ya);
      dst[o + x] = clamp8(rint(f32(top + bot)));
    }
  }
  return dst;
}

// computeResizeAreaTab of modules/imgproc/src/resize.cpp: (destination index, source index, float weight) triples
function areaTab(ssize, dsize, scale) {
  const di = [], si = [], al = [];
  for (let dx = 0; dx < dsize; dx++) {
    const fsx1 = dx * scale, fsx2 = fsx1 + scale;
    const cell = Math.min(scale, ssize - fsx1);
    let sx1 = Math.ceil(fsx1), sx2 = Math.floor(fsx2);
    sx2 = Math.min(sx2, ssize - 1);
    sx1 = Math.min(sx1, sx2);
    if (sx1 - fsx1 > 1e-3) { di.push(dx); si.push(sx1 - 1); al.push(f32((sx1 - fsx1) / cell)); }
    for (let sx = sx1; sx < sx2; sx++) { di.push(dx); si.push(sx); al.push(f32(1 / cell)); }
    if (fsx2 - sx2 > 1e-3) { di.push(dx); si.push(sx2); al.push(f32(Math.min(Math.min(fsx2 - sx2, 1), cell) / cell)); }
  }
  return { di: Int32Array.from(di), si: Int32Array.from(si), al: Float32Array.from(al) };
}

// cv::resize(INTER_AREA) for a uniform shrink by `scale` = dst / src (fx = fy as panels.py passes them).
// Integer factors go through resizeAreaFast as in OpenCV, others through ResizeArea_Invoker (float sums).
export function resizeArea(src, sw, sh, dw, dh, scaleX, scaleY) {
  const isx = Math.round(scaleX), isy = Math.round(scaleY);
  const dst = new Uint8Array(dw * dh);
  if (Math.abs(scaleX - isx) < 2.220446049250313e-16 && Math.abs(scaleY - isy) < 2.220446049250313e-16 &&
      dw * isx <= sw && dh * isy <= sh) {
    // resizeAreaFast: the mean of each isx x isy block; the 2x2 case is the SIMD (a+b+c+d+2)>>2
    const n = isx * isy, sc = f32(1 / n);
    for (let y = 0; y < dh; y++) for (let x = 0; x < dw; x++) {
      let s = 0;
      for (let j = 0; j < isy; j++) { const o = (y * isy + j) * sw + x * isx; for (let i = 0; i < isx; i++) s += src[o + i]; }
      dst[y * dw + x] = n === 4 ? (s + 2) >> 2 : clamp8(rint(f32(s * sc)));
    }
    return dst;
  }
  const xt = areaTab(sw, dw, scaleX), yt = areaTab(sh, dh, scaleY);
  const buf = new Float32Array(dw), sum = new Float32Array(dw);
  const xdi = xt.di, xsi = xt.si, xal = xt.al, nx = xdi.length;
  let prev = yt.di[0];
  for (let j = 0; j < yt.di.length; j++) {
    const beta = yt.al[j], dy = yt.di[j], so = yt.si[j] * sw;
    buf.fill(0);
    for (let k = 0; k < nx; k++) buf[xdi[k]] += f32(src[so + xsi[k]] * xal[k]);
    if (dy !== prev) {
      const o = prev * dw;
      for (let x = 0; x < dw; x++) { dst[o + x] = clamp8(rint(sum[x])); sum[x] = f32(beta * buf[x]); }
      prev = dy;
    } else {
      for (let x = 0; x < dw; x++) sum[x] += f32(beta * buf[x]);
    }
  }
  const o = prev * dw;
  for (let x = 0; x < dw; x++) dst[o + x] = clamp8(rint(sum[x]));
  return dst;
}

// interpolateCubic (A = -0.75). cv2 5.0 gives these pixels when the source position and the coefficients are
// computed in double (measured: float32 there leaves about 1 pixel in 5000 off by one)
function cubicCoefs(x) {
  const A = -0.75;
  const c0 = ((A * (x + 1) - 5 * A) * (x + 1) + 8 * A) * (x + 1) - 4 * A;
  const c1 = ((A + 2) * x - (A + 3)) * x * x + 1;
  const c2 = ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1;
  return [c0, c1, c2, 1 - c0 - c1 - c2];
}

// cv::resize(INTER_CUBIC) for 8-bit images as cv2 5.0 does it: a horizontal then a vertical pass in floating point,
// rounded once at the end (the 11-bit fixed point path of OpenCV 4 differs by 1 on about 4 % of the pixels,
// measured), border pixels replicated
export function resizeCubic(src, sw, sh, dw, dh, scaleX, scaleY) {
  const xofs = new Int32Array(dw), ax = new Float64Array(dw * 4);
  for (let dx = 0; dx < dw; dx++) {
    const fx = (dx + 0.5) * scaleX - 0.5, sx = Math.floor(fx);
    xofs[dx] = sx;
    ax.set(cubicCoefs(fx - sx), dx * 4);
  }
  const clampX = v => (v < 0 ? 0 : v >= sw ? sw - 1 : v);
  // the horizontal pass of each source row is needed by up to four destination rows: cache it by row
  const rows = new Map();
  const hrow = sy => {
    let r = rows.get(sy);
    if (r) return r;
    r = new Float64Array(dw);
    const o = sy * sw;
    for (let dx = 0; dx < dw; dx++) {
      const sx = xofs[dx], k = dx * 4;
      if (sx >= 1 && sx + 2 < sw) {
        r[dx] = src[o + sx - 1] * ax[k] + src[o + sx] * ax[k + 1] + src[o + sx + 1] * ax[k + 2] + src[o + sx + 2] * ax[k + 3];
      } else {
        r[dx] = src[o + clampX(sx - 1)] * ax[k] + src[o + clampX(sx)] * ax[k + 1] + src[o + clampX(sx + 1)] * ax[k + 2] +
                src[o + clampX(sx + 2)] * ax[k + 3];
      }
    }
    rows.set(sy, r);
    if (rows.size > 8) rows.delete(rows.keys().next().value);
    return r;
  };
  const dst = new Uint8Array(dw * dh);
  const clampY = v => (v < 0 ? 0 : v >= sh ? sh - 1 : v);
  for (let dy = 0; dy < dh; dy++) {
    const fy = (dy + 0.5) * scaleY - 0.5, sy = Math.floor(fy);
    const b = cubicCoefs(fy - sy);
    const r0 = hrow(clampY(sy - 1)), r1 = hrow(clampY(sy)), r2 = hrow(clampY(sy + 1)), r3 = hrow(clampY(sy + 2));
    const o = dy * dw;
    for (let dx = 0; dx < dw; dx++) {
      const v = r0[dx] * b[0] + r1[dx] * b[1] + r2[dx] * b[2] + r3[dx] * b[3];
      dst[o + dx] = clamp8(rint(v));
    }
  }
  return dst;
}

// cv2.resize(part, None, fx=scale, fy=scale, interpolation=AREA if scale < 1 else CUBIC) with scale = 1600 / width
export function resizeToWidth(src, sw, sh, width = PANEL_WIDTH) {
  const scale = width / sw;
  const dw = rint(sw * scale), dh = rint(sh * scale);
  const inv = 1 / scale;   // OpenCV keeps fx and maps with 1 / fx, not with dsize / ssize
  const data = scale < 1 ? resizeArea(src, sw, sh, dw, dh, inv, inv) : resizeCubic(src, sw, sh, dw, dh, inv, inv);
  return { width: dw, height: dh, data };
}

function crop(src, w, h, x0, x1) {
  const cw = x1 - x0, out = new Uint8Array(cw * h);
  for (let y = 0; y < h; y++) out.set(src.subarray(y * w + x0, y * w + x1), y * cw);
  return out;
}

// The whole of panels.make_frame except the JPEG file. sides: 'auto' | ['L', 'R'] | ['F'] ...
export function makePanels(gray, sides = 'auto') {
  const { width: w, height: h, data } = gray;
  const enh = clahe(data, w, h, 2.5, 8, 8);
  const ov = Math.trunc(w * 0.045);
  const half = Math.trunc(w / 2);
  const ranges = { L: [0, Math.min(w, half + ov)], R: [Math.max(0, half - ov), w], F: [0, w] };
  if (sides === 'auto' || (Array.isArray(sides) && sides.length === 1 && sides[0] === 'auto')) {
    sides = h > SINGLE_RATIO * w ? ['F'] : ['L', 'R'];
  }
  return sides.map(side => {
    const [x0, x1] = ranges[side];
    const part = side === 'F' ? enh : crop(enh, w, h, x0, x1);
    const r = resizeToWidth(part, x1 - x0, h);
    return { side, width: r.width, height: r.height, data: r.data, x0 };
  });
}
