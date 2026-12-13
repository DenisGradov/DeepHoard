// Line masks -> line boxes: a port of nafrec.seg_inference.masks_to_polygons for the line part (the region part is
// not used by the search), with segment_rfdetr.py's rounding and order.
//   1. each mask: bilinear upsample of the 192 x 192 logits to the resized image (torch, align_corners=False), > 0
//   2. cv2.findContours(RETR_EXTERNAL, CHAIN_APPROX_SIMPLE), contours of >= 3 points
//   3. area (shoelace) / mask area > 7e-5, points scaled to the panel and rounded half to even
//   4. merge_polygons(iou 0.3, overlap 0.5, verticality): pairs merged by union-find when
//      inter / union * iou_y > 0.3 or inter / min(area) * iou_y > 0.5; confidence = mean of the merged ones
//   5. slivers: min(box width, box height) <= 0.01 * min(panel h, w) dropped
//   6. boxes = min / max of the polygon points; sorted by (y0 + y1, x0)
// Where shapely is used (make_valid, intersection, union) the areas are computed exactly by a sweep over the
// polygon edges with the even-odd rule, which equals shapely's results for these pixel contours (they are simple
// or only touch themselves). A merged group gets the bounding box of the area of its members (shapely drops the
// zero-width spikes there); shapely would also split a merged group whose union falls apart into separate
// polygons, which needs a member that make_valid cuts into pieces: not handled, the group keeps one box.

const f32 = Math.fround;

function rint(v) {
  const r = Math.round(v);
  return (r - v === 0.5 && (r & 1)) ? r - 1 : r;
}

// ---- 1. mask upsample ------------------------------------------------------------------------------------------

// torch upsample_bilinear2d (align_corners=False) index tables, float32 as in the CUDA kernel
function linTab(inSize, outSize) {
  const scale = f32(inSize / outSize);
  const i0 = new Int32Array(outSize), i1 = new Int32Array(outSize), l1 = new Float32Array(outSize), l0 = new Float32Array(outSize);
  for (let d = 0; d < outSize; d++) {
    const r = Math.max(f32(f32(scale * f32(d + 0.5)) - 0.5), 0);
    const s = Math.trunc(r);
    i0[d] = s; i1[d] = s + (s < inSize - 1 ? 1 : 0); l1[d] = f32(r - s); l0[d] = f32(1 - l1[d]);
  }
  return { i0, i1, l0, l1 };
}

const tabCache = new Map();
function tabs(mh, mw, th, tw) {
  const key = `${mh},${mw},${th},${tw}`;
  let t = tabCache.get(key);
  if (!t) { t = { y: linTab(mh, th), x: linTab(mw, tw) }; tabCache.set(key, t); if (tabCache.size > 16) tabCache.delete(tabCache.keys().next().value); }
  return t;
}

// One mask (mh x mw logits) -> the binary mask at th x tw, only inside the window where it can be positive: an
// interpolated value is a convex mix of its four source samples, so it is > 0 only next to a positive sample.
// Returns {x0, y0, w, h, data} (window in target pixels) or null when the mask is empty.
export function upsampleMask(logits, off, mh, mw, th, tw) {
  let r0 = mh, r1 = -1, c0 = mw, c1 = -1;
  for (let y = 0; y < mh; y++) {
    const o = off + y * mw;
    for (let x = 0; x < mw; x++) if (logits[o + x] > 0) { if (y < r0) r0 = y; if (y > r1) r1 = y; if (x < c0) c0 = x; if (x > c1) c1 = x; }
  }
  if (r1 < 0) return null;
  const T = tabs(mh, mw, th, tw);
  // target rows / columns whose source pair touches [r0, r1] / [c0, c1]
  let ya = 0; while (ya < th && T.y.i1[ya] < r0) ya++;
  let yb = th - 1; while (yb >= 0 && T.y.i0[yb] > r1) yb--;
  let xa = 0; while (xa < tw && T.x.i1[xa] < c0) xa++;
  let xb = tw - 1; while (xb >= 0 && T.x.i0[xb] > c1) xb--;
  if (yb < ya || xb < xa) return null;
  const w = xb - xa + 1, h = yb - ya + 1, data = new Uint8Array(w * h);
  let any = false;
  for (let y = ya; y <= yb; y++) {
    const s0 = off + T.y.i0[y] * mw, s1 = off + T.y.i1[y] * mw, h0 = T.y.l0[y], h1 = T.y.l1[y], o = (y - ya) * w - xa;
    for (let x = xa; x <= xb; x++) {
      const a = T.x.i0[x], b = T.x.i1[x], w0 = T.x.l0[x], w1 = T.x.l1[x];
      const top = f32(f32(w0 * logits[s0 + a]) + f32(w1 * logits[s0 + b]));
      const bot = f32(f32(w0 * logits[s1 + a]) + f32(w1 * logits[s1 + b]));
      if (f32(f32(h0 * top) + f32(h1 * bot)) > 0) { data[o + x] = 1; any = true; }
    }
  }
  return any ? { x0: xa, y0: ya, w, h, data } : null;
}

// ---- 2. contours ------------------------------------------------------------------------------------------------

const CX = [1, 1, 0, -1, -1, -1, 0, 1], CY = [0, -1, -1, -1, 0, 1, 1, 1];

// cv2.findContours(mask, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE): the outer border of every 8-connected component that
// is not inside a hole of another one, followed as icvFetchContour does (start at the component's first pixel in
// raster order, clockwise search for the previous point, counter-clockwise search for the next, a point written
// where the chain code changes). Returns arrays [x0, y0, x1, y1, ...] in mask coordinates (+ ox, oy).
export function externalContours(bin, w, h, ox = 0, oy = 0) {
  const W = w + 2, H = h + 2, img = new Uint8Array(W * H);
  for (let y = 0; y < h; y++) img.set(bin.subarray(y * w, (y + 1) * w), (y + 1) * W + 1);
  // background reachable from the frame (4-connected, the dual of 8-connected foreground)
  const outer = new Uint8Array(W * H), stack = new Int32Array(W * H);
  let sp = 0;
  outer[0] = 1; stack[sp++] = 0;
  const N = W * H;
  const visit = q => { if (!img[q] && !outer[q]) { outer[q] = 1; stack[sp++] = q; } };
  while (sp) {
    const p = stack[--sp], x = p % W;
    if (x > 0) visit(p - 1);
    if (x < W - 1) visit(p + 1);
    if (p >= W) visit(p - W);
    if (p + W < N) visit(p + W);
  }
  const D = [1, -W + 1, -W, -W - 1, -1, W - 1, W, W + 1];
  const D16 = D.concat(D);
  const seen = new Uint8Array(W * H), out = [];
  for (let y = 1; y <= h; y++) {
    for (let x = 1; x <= w; x++) {
      const i0 = y * W + x;
      if (!img[i0] || seen[i0]) continue;
      // label the whole component (8-connected) so its other pixels do not start contours
      sp = 0; seen[i0] = 1; stack[sp++] = i0;
      while (sp) {
        const p = stack[--sp];
        for (let k = 0; k < 8; k++) { const q = p + D[k]; if (img[q] && !seen[q]) { seen[q] = 1; stack[sp++] = q; } }
      }
      if (!outer[i0 - 1]) continue;   // inside a hole of another component: RETR_EXTERNAL leaves it out
      const pts = [];
      let s = 4, i1;
      do { s = (s - 1) & 7; i1 = i0 + D[s]; } while (img[i1] === 0 && s !== 4);
      let px = x - 1 + ox, py = y - 1 + oy;
      if (s === 4) { out.push([px, py]); continue; }   // a single pixel
      let i3 = i0, prev = s ^ 4;
      for (;;) {
        let i4;
        for (;;) { s++; i4 = i3 + D16[s]; if (img[i4] !== 0) break; }
        s &= 7;
        if (s !== prev) { pts.push(px, py); prev = s; }
        px += CX[s]; py += CY[s];
        if (i4 === i0 && i3 === i1) break;
        i3 = i4;
        s = (s + 4) & 7;
      }
      out.push(pts);
    }
  }
  // OpenCV lists the contours last found first
  return out.reverse();
}

// nafrec calculate_polygon_area (shoelace)
function shoelace(p) {
  const n = p.length / 2;
  let s = 0;
  for (let i = 0; i < n; i++) { const j = (i + 1) % n; s += p[2 * i] * p[2 * j + 1] - p[2 * i + 1] * p[2 * j]; }
  return 0.5 * Math.abs(s);
}

// ---- 4. polygon areas by an even-odd sweep ---------------------------------------------------------------------

function makePoly(p, conf) {
  const n = p.length / 2, edges = [];
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let i = 0; i < n; i++) {
    const ax = p[2 * i], ay = p[2 * i + 1], j = (i + 1) % n, bx = p[2 * j], by = p[2 * j + 1];
    if (ax < x0) x0 = ax; if (ax > x1) x1 = ax; if (ay < y0) y0 = ay; if (ay > y1) y1 = ay;
    if (ay === by) continue;
    edges.push(ay < by ? { x: ax, y: ay, ye: by, k: (bx - ax) / (by - ay), xe: bx } : { x: bx, y: by, ye: ay, k: (ax - bx) / (ay - by), xe: ax });
  }
  edges.sort((a, b) => a.y - b.y);
  return { pts: p, conf, edges, box: [x0, y0, x1, y1], area: 0 };
}

// y of a proper crossing of two edges strictly between lo and hi, or NaN
function crossY(e, f, lo, hi) {
  const ya = Math.max(e.y, f.y, lo), yb = Math.min(e.ye, f.ye, hi);
  if (yb <= ya) return NaN;
  const da = (e.x + (ya - e.y) * e.k) - (f.x + (ya - f.y) * f.k);
  const db = (e.x + (yb - e.y) * e.k) - (f.x + (yb - f.y) * f.k);
  if ((da < 0 && db > 0) || (da > 0 && db < 0)) return ya + (yb - ya) * da / (da - db);
  return NaN;
}

// Sweep the polygons' edges between lo and hi; calls fn(ya, yb, sets) per slab, where sets[i] are the sorted x
// crossings of polygon i at the slab's middle, as [x, edge] pairs. Inside a slab no edges cross and no vertex lies,
// so every crossing moves linearly and every length is linear in y: the value at the middle times the height is
// exact.
function sweep(polys, lo, hi, fn) {
  const all = [];
  polys.forEach((P, t) => { for (const e of P.edges) if (e.ye > lo && e.y < hi) all.push([e, t]); });
  const ys = [lo, hi];
  for (const [e] of all) { if (e.y > lo && e.y < hi) ys.push(e.y); if (e.ye > lo && e.ye < hi) ys.push(e.ye); }
  for (let i = 0; i < all.length; i++) {
    const e = all[i][0];
    for (let j = i + 1; j < all.length; j++) {
      const f = all[j][0];
      if (f.y >= e.ye || e.y >= f.ye) continue;
      if (Math.max(e.x, e.xe) < Math.min(f.x, f.xe) || Math.max(f.x, f.xe) < Math.min(e.x, e.xe)) continue;
      const y = crossY(e, f, lo, hi);
      if (y === y) ys.push(y);
    }
  }
  ys.sort((a, b) => a - b);
  all.sort((a, b) => a[0].y - b[0].y);
  let next = 0, active = [];
  for (let k = 0; k + 1 < ys.length; k++) {
    const ya = ys[k], yb = ys[k + 1];
    if (yb <= ya) continue;
    const ym = (ya + yb) / 2;
    while (next < all.length && all[next][0].y < ym) active.push(all[next++]);
    active = active.filter(a => a[0].ye > ym);
    const sets = polys.map(() => []);
    for (const [e, t] of active) sets[t].push([e.x + (ym - e.y) * e.k, e]);
    for (const s of sets) s.sort((a, b) => a[0] - b[0]);
    fn(ya, yb, ym, sets);
  }
}

function setLen(s) {
  let l = 0;
  for (let i = 0; i + 1 < s.length; i += 2) l += s[i + 1][0] - s[i][0];
  return l;
}

// length of the intersection of two even-odd interval sets
function interLen(a, b) {
  let i = 0, j = 0, l = 0;
  while (i + 1 < a.length && j + 1 < b.length) {
    const lo = Math.max(a[i][0], b[j][0]), hi = Math.min(a[i + 1][0], b[j + 1][0]);
    if (hi > lo) l += hi - lo;
    if (a[i + 1][0] < b[j + 1][0]) i += 2; else j += 2;
  }
  return l;
}

function polyArea(P) {
  let s = 0;
  sweep([P], P.box[1], P.box[3], (ya, yb, ym, [a]) => { s += setLen(a) * (yb - ya); });
  return s;
}

function interArea(A, B) {
  const lo = Math.max(A.box[1], B.box[1]), hi = Math.min(A.box[3], B.box[3]);
  if (hi <= lo || Math.max(A.box[0], B.box[0]) >= Math.min(A.box[2], B.box[2])) return 0;
  let s = 0;
  sweep([A, B], lo, hi, (ya, yb, ym, [a, b]) => { s += interLen(a, b) * (yb - ya); });
  return s;
}

// bounding box of the part of P that has area (what shapely keeps of a polygon after make_valid and union)
function areaBox(P) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  sweep([P], P.box[1], P.box[3], (ya, yb, ym, [a]) => {
    for (let i = 0; i + 1 < a.length; i += 2) {
      if (a[i + 1][0] - a[i][0] <= 0) continue;
      const l = a[i][1], r = a[i + 1][1];
      const xl = Math.min(l.x + (ya - l.y) * l.k, l.x + (yb - l.y) * l.k);
      const xr = Math.max(r.x + (ya - r.y) * r.k, r.x + (yb - r.y) * r.k);
      if (xl < x0) x0 = xl; if (xr > x1) x1 = xr; if (ya < y0) y0 = ya; if (yb > y1) y1 = yb;
    }
  });
  return x1 < x0 ? P.box.slice() : [x0, y0, x1, y1];
}

function intervalIou(a1, a2, b1, b2) {
  const inter = Math.max(0, Math.min(a2, b2) - Math.max(a1, b1)), uni = Math.max(a2, b2) - Math.min(a1, b1);
  return uni <= 0 ? 0 : inter / uni;
}

// ---- the whole post-processing ---------------------------------------------------------------------------------

/**
 * masks: list of {mask: {x0, y0, w, h, data} binary window at the mask resolution (mh x mw), conf}
 * maskHW: [mh, mw] (the size the masks were upsampled to: nafrec's resized image), imageHW: [H, W] of the panel.
 * Returns [{bbox: [x0, y0, x1, y1], conf}] as segment_rfdetr.py writes them.
 */
export function masksToLines(masks, maskHW, imageHW, opt = {}) {
  const pct = opt.percentage ?? 7e-5, iouThr = opt.iou ?? 0.3, ovThr = opt.overlap ?? 0.5, sliver = opt.sliver ?? 0.01;
  const [mh, mw] = maskHW, [H, W] = imageHW;
  const sx = W / mw, sy = H / mh, marea = mh * mw;
  const polys = [];
  for (const { mask, conf } of masks) {
    if (!mask) continue;
    for (const c of externalContours(mask.data, mask.w, mask.h, mask.x0, mask.y0)) {
      if (c.length < 6) continue;
      if (!(shoelace(c) / marea > pct)) continue;
      const p = new Float64Array(c.length);
      for (let i = 0; i < c.length; i += 2) { p[i] = rint(c[i] * sx); p[i + 1] = rint(c[i + 1] * sy); }
      polys.push(makePoly(p, conf));
    }
  }
  const n = polys.length;
  for (const P of polys) P.area = polyArea(P);
  const parent = Array.from({ length: n }, (_, i) => i);
  const find = x => { while (parent[x] !== x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; };
  for (let i = 0; i < n; i++) {
    const A = polys[i];
    for (let j = i + 1; j < n; j++) {
      const B = polys[j];
      if (A.box[0] > B.box[2] || B.box[0] > A.box[2] || A.box[1] > B.box[3] || B.box[1] > A.box[3]) continue;
      const inter = interArea(A, B);
      if (!(inter > 0)) continue;
      const iy = intervalIou(A.box[1], A.box[3], B.box[1], B.box[3]);
      let merge = inter / (A.area + B.area - inter) * iy > iouThr;
      if (!merge && ovThr) merge = inter / Math.min(A.area, B.area) * iy > ovThr;
      if (merge) { const a = find(i), b = find(j); if (a !== b) parent[a] = b; }
    }
  }
  const groups = new Map();
  for (let i = 0; i < n; i++) { const r = find(i); if (!groups.has(r)) groups.set(r, []); groups.get(r).push(i); }
  const minSide = sliver * Math.min(H, W), lines = [];
  for (const idx of groups.values()) {
    let box, conf;
    if (idx.length === 1) {
      box = polys[idx[0]].box; conf = polys[idx[0]].conf;
    } else {
      box = [Infinity, Infinity, -Infinity, -Infinity]; conf = 0;
      for (const i of idx) {
        const b = areaBox(polys[i]);
        box = [Math.min(box[0], b[0]), Math.min(box[1], b[1]), Math.max(box[2], b[2]), Math.max(box[3], b[3])];
        conf += polys[i].conf;
      }
      conf /= idx.length;
      box = box.map(Math.trunc);   // np.array(exterior.coords).astype(np.int32)
    }
    if (Math.min(box[2] - box[0], box[3] - box[1]) <= minSide) continue;
    lines.push({ bbox: box.map(v => rint(v)), conf: Number(conf.toFixed(3)) });
  }
  lines.sort((a, b) => (a.bbox[1] + a.bbox[3]) - (b.bbox[1] + b.bbox[3]) || a.bbox[0] - b.bbox[0]);
  return lines;
}
