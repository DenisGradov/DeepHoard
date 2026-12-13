// RF-DETR text-line model (Kansallisarkisto rfdetr-textline-textregion-detection-2xl, exported to ONNX): the input
// tensor, the run, and the selection of rfdetr's PostProcess, as nafrec.seg_inference.predict_masks does them in
// torch.
//   input (1, 3, 768, 768) float32; outputs dets (1, 300, 4), labels (1, 300, 91) logits, masks (1, 300, 192, 192)
//   mask logits.

const f32 = Math.fround;
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];

// torchvision Resize(size=None, max_size=768): the longer side becomes max_size, the shorter one int(max * s / l)
export function nafrecSize(h, w, maxSize = 768) {
  if (h <= maxSize && w <= maxSize) return [h, w];
  const short = Math.min(h, w), long = Math.max(h, w);
  const ns = Math.trunc(maxSize * short / long);
  return w <= h ? [maxSize, ns] : [ns, maxSize];
}

// Weights of torch's antialiased bilinear resize for uint8 (aten UpSampleKernel.cpp,
// _compute_index_ranges_int16_weights): triangle filter widened by the scale, normalised in double, then int16
// with the largest precision that keeps every weight under 2^15.
function aaWeights(inSize, outSize) {
  const scale = inSize / outSize;
  const support = scale >= 1 ? scale : 1;
  const invscale = scale >= 1 ? 1 / scale : 1;
  const maxInterp = Math.ceil(support) * 2 + 1;
  const xmin = new Int32Array(outSize), xsize = new Int32Array(outSize);
  const wd = new Float64Array(outSize * maxInterp);
  let wtMax = 0;
  for (let i = 0; i < outSize; i++) {
    const center = scale * (i + 0.5);
    const lo = Math.max(Math.trunc(center - support + 0.5), 0);
    let n = Math.min(Math.trunc(center + support + 0.5), inSize) - lo;
    n = Math.max(0, Math.min(n, maxInterp));
    let total = 0;
    for (let j = 0; j < n; j++) {
      const x = Math.abs((j + lo - center + 0.5) * invscale);
      const w = x < 1 ? 1 - x : 0;
      wd[i * maxInterp + j] = w; total += w;
    }
    if (total !== 0) for (let j = 0; j < n; j++) { wd[i * maxInterp + j] /= total; wtMax = Math.max(wtMax, wd[i * maxInterp + j]); }
    xmin[i] = lo; xsize[i] = n;
  }
  let prec = 0;
  for (; prec < 22; prec++) if (Math.trunc(0.5 + wtMax * (1 << (prec + 1))) >= (1 << 15)) break;
  const wi = new Int32Array(outSize * maxInterp);
  for (let k = 0; k < wi.length; k++) {
    const v = wd[k] * (1 << prec);
    wi[k] = v < 0 ? Math.trunc(-0.5 + v) : Math.trunc(0.5 + v);
  }
  return { xmin, xsize, w: wi, k: maxInterp, prec };
}

// torch.nn.functional.interpolate(uint8, mode='bilinear', antialias=True) on CPU, which torchvision's Resize uses for
// uint8 tensors: horizontal pass to uint8, then vertical pass to uint8, each rounded in fixed point.
export function resizeAAuint8(src, sw, sh, dw, dh) {
  let cur = src, cw = sw;
  if (dw !== sw) {
    const W = aaWeights(sw, dw), out = new Uint8Array(dw * sh), half = 1 << (W.prec - 1), div = 2 ** W.prec;
    for (let y = 0; y < sh; y++) {
      const o = y * sw;
      for (let x = 0; x < dw; x++) {
        let s = half;
        const lo = W.xmin[x], n = W.xsize[x], b = x * W.k;
        for (let j = 0; j < n; j++) s += src[o + lo + j] * W.w[b + j];
        const v = Math.floor(s / div);
        out[y * dw + x] = v < 0 ? 0 : v > 255 ? 255 : v;
      }
    }
    cur = out; cw = dw;
  }
  if (dh !== sh) {
    const W = aaWeights(sh, dh), out = new Uint8Array(cw * dh), half = 1 << (W.prec - 1), div = 2 ** W.prec;
    const acc = new Float64Array(cw);
    for (let y = 0; y < dh; y++) {
      acc.fill(half);
      const lo = W.xmin[y], n = W.xsize[y], b = y * W.k;
      for (let j = 0; j < n; j++) {
        const wj = W.w[b + j], o = (lo + j) * cw;
        for (let x = 0; x < cw; x++) acc[x] += cur[o + x] * wj;
      }
      for (let x = 0; x < cw; x++) { const v = Math.floor(acc[x] / div); out[y * cw + x] = v < 0 ? 0 : v > 255 ? 255 : v; }
    }
    cur = out;
  }
  return cur;
}

// Source index and weights of torch's bilinear resize, align_corners=False, no antialias (float32 as on the GPU)
function linTab(inSize, outSize) {
  const scale = f32(inSize / outSize);
  const i0 = new Int32Array(outSize), i1 = new Int32Array(outSize), l1 = new Float32Array(outSize);
  for (let d = 0; d < outSize; d++) {
    const r = Math.max(f32(f32(scale * f32(d + 0.5)) - 0.5), 0);
    const s = Math.trunc(r);
    i0[d] = s; i1[d] = s + (s < inSize - 1 ? 1 : 0); l1[d] = f32(r - s);
  }
  return { i0, i1, l1 };
}

// The model input from a panel: nafrec resize (longer side 768, antialiased, uint8), /255, rfdetr's resize to the
// model shape (bilinear, no antialias), ImageNet normalisation. The grayscale panel stands for the three equal RGB
// channels torchvision reads from it. Returns the tensor data and the (h, w) the masks are upsampled to.
export function modelInput(gray, maxSize = 768, shape = [768, 768]) {
  const { width: w, height: h, data } = gray;
  const [th, tw] = nafrecSize(h, w, maxSize);
  const small = resizeAAuint8(data, w, h, tw, th);
  const [H, W] = shape;
  const ty = linTab(th, H), tx = linTab(tw, W);
  const plane = new Float32Array(H * W);
  const lv = new Float32Array(256);
  for (let v = 0; v < 256; v++) lv[v] = f32(v / 255);
  for (let y = 0; y < H; y++) {
    const r0 = ty.i0[y] * tw, r1 = ty.i1[y] * tw, b = ty.l1[y], a = f32(1 - b);
    for (let x = 0; x < W; x++) {
      const c0 = tx.i0[x], c1 = tx.i1[x], q = tx.l1[x], p = f32(1 - q);
      const top = f32(f32(p * lv[small[r0 + c0]]) + f32(q * lv[small[r0 + c1]]));
      const bot = f32(f32(p * lv[small[r1 + c0]]) + f32(q * lv[small[r1 + c1]]));
      plane[y * W + x] = f32(f32(a * top) + f32(b * bot));
    }
  }
  const out = new Float32Array(3 * H * W);
  for (let c = 0; c < 3; c++) {
    const m = f32(MEAN[c]), s = f32(STD[c]), o = c * H * W;
    for (let i = 0; i < H * W; i++) out[o + i] = f32(f32(plane[i] - m) / s);
  }
  return { data: out, dims: [1, 3, H, W], targetHW: [th, tw], small };
}

// rfdetr PostProcess._select_topk + the predict() threshold: sigmoid over queries x classes, the top 300 by score
// (ties by flat index), kept when score > conf. Returns them in that order.
export function selectDetections(logits, Q, C, conf = 0.15, numSelect = 300) {
  const n = Q * C, cand = [];
  const prob = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    prob[i] = 1 / (1 + Math.exp(-logits[i]));
    if (prob[i] > conf) cand.push(i);
  }
  // when more than numSelect pass, the full sort decides which survive; all of the survivors pass the threshold
  cand.sort((a, b) => prob[b] - prob[a] || a - b);
  return cand.slice(0, numSelect).map(i => ({ query: Math.floor(i / C), label: i % C, score: prob[i] }));
}
