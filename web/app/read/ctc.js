// The CTC keyword passes over the posteriors of the small line reader: deephoard/ctc.py (classes, viterbi_lines)
// and the split-word part of deephoard/v3core.py (ext_of, anchored, line_pairs, split_best).
//
// Posteriors are kept per line: lps[i] is a Float32Array of T_i x C log-probabilities, each frame already
// normalised by its best class (as search.crnn_pass does). All sums are rounded to float32 at the same points as
// the torch code, and every tie is broken the way torch breaks it (first index), so scores, spans and the chosen
// lines are the same numbers, not only close ones.

export const NEG = -1e4;
export const FL = -60.0;
export const WIN = 120;
export const HY = '-\u2013\u2014=\u00ac';
const MINP = 2;
const FOLD = { 'е': 'еѣЕѢ', 'ѣ': 'еѣЕѢ', 'и': 'иіїИІЇ', 'і': 'иіїИІЇ', 'ф': 'фѳФѲ' };
const f32 = Math.fround;

// ctc.classes: class ids of a letter with case and the pre-reform letters folded.
export function classes(ch, c2i) {
  const alts = FOLD[ch.toLowerCase()] ?? (ch.toLowerCase() + ch.toUpperCase());
  const ids = new Set();
  for (const c of alts) if (c2i.has(c)) ids.add(c2i.get(c));
  return [...ids].sort((a, b) => a - b);
}

// v3core.ext_of: allowed classes per CTC state (letters with blank states between them); null if a letter is unknown.
export function extOf(s, c2i) {
  const cls = [];
  for (const ch of s) {
    if (ch === ' ') cls.push([...new Set([0, ...classes(ch, c2i)])].sort((a, b) => a - b));
    else cls.push(classes(ch, c2i));
  }
  if (cls.some(c => !c.length)) return null;
  const ext = [];
  cls.forEach((c, j) => { if (j) ext.push([0]); ext.push(c); });
  return ext;
}

const sameSet = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
const isBlank = c => c.length === 1 && c[0] === 0;

// Shared emission table: per frame the best log-probability of every distinct class set used by the keywords.
function emissions(lp, T, C, sets) {
  const U = sets.length, em = new Float32Array(T * U);
  for (let t = 0; t < T; t++) {
    const zt = t * C;
    for (let u = 0; u < U; u++) {
      const cl = sets[u];
      let m = -Infinity;
      for (let i = 0; i < cl.length; i++) { const v = lp[zt + cl[i]]; if (v > m) m = v; }
      em[t * U + u] = m;
    }
  }
  return em;
}

function compile(exts) {
  const setId = new Map(), sets = [];
  const kst = exts.map(e => Int32Array.from(e.map(cl => {
    const key = cl.join(',');
    if (!setId.has(key)) { setId.set(key, sets.length); sets.push(cl); }
    return setId.get(key);
  })));
  const skip = exts.map(e => e.map((c, j) => j >= 2 && !isBlank(c) && !sameSet(c, e[j - 2])));
  const S = Math.max(...exts.map(e => e.length));
  return { sets, kst, skip, S };
}

// ctc.viterbi_lines: keyword Viterbi with free start and end on every line.
// -> { end, t0, t1 }: Float32Array / Int32Array, L x K row-major.
export function viterbiLines(lps, lens, C, exts) {
  const L = lps.length, K = exts.length;
  const { sets, kst, skip, S } = compile(exts);
  const U = sets.length;
  const end = new Float32Array(L * K).fill(NEG), t0o = new Int32Array(L * K), t1o = new Int32Array(L * K);
  const delta = new Float32Array(S), start = new Int32Array(S), nd = new Float32Array(S), ns = new Int32Array(S);
  for (let l = 0; l < L; l++) {
    const n = lens[l];
    const em = emissions(lps[l], n, C, sets);
    for (let k = 0; k < K; k++) {
      const st = kst[k], sk = skip[k], Sk = st.length, last = Sk - 1;
      delta.fill(NEG, 0, Sk); start.fill(0, 0, Sk);
      let bestEnd = NEG, b0 = 0, b1 = 0;
      for (let t = 0; t < n; t++) {
        const eo = t * U;
        for (let j = 0; j < Sk; j++) {
          let b = delta[j], s = start[j];                                           // stay
          if (j >= 1 && delta[j - 1] > b) { b = delta[j - 1]; s = start[j - 1]; }  // move
          if (j >= 2 && sk[j] && delta[j - 2] > b) { b = delta[j - 2]; s = start[j - 2]; }  // skip a blank
          if (j === 0 && b < 0) { b = 0; s = t; }                                   // free start
          nd[j] = b + em[eo + st[j]]; ns[j] = s;
        }
        for (let j = 0; j < Sk; j++) { delta[j] = nd[j]; start[j] = ns[j]; }
        if (delta[last] > bestEnd) { bestEnd = delta[last]; b0 = start[last]; b1 = t; }
      }
      end[l * K + k] = bestEnd; t0o[l * K + k] = b0; t1o[l * K + k] = b1;
    }
  }
  return { end, t0: t0o, t1: t1o };
}

// v3core.anchored: end-anchored keyword Viterbi on windows (row r valid for frames 0..Tl[r]-1), the keyword may be
// followed by blank / hyphen / blank. -> { res, rst }: L x K score at frame Tl-1 and the start frame of that path.
export function anchored(wins, Tl, C, exts, hyCls) {
  const L = wins.length, K = exts.length;
  const ex = exts.map(e => [...e, [0], hyCls, [0]]);
  const { sets, kst, skip, S } = compile(ex);
  const U = sets.length;
  const res = new Float32Array(L * K).fill(NEG), rst = new Int32Array(L * K);
  const delta = new Float32Array(S), start = new Int32Array(S), nd = new Float32Array(S), ns = new Int32Array(S);
  for (let r = 0; r < L; r++) {
    const n = Tl[r];
    const em = emissions(wins[r], n, C, sets);
    for (let k = 0; k < K; k++) {
      const st = kst[k], sk = skip[k], Sk = st.length, last = Sk - 4;
      delta.fill(NEG, 0, Sk); start.fill(0, 0, Sk);
      for (let t = 0; t < n; t++) {
        const eo = t * U;
        for (let j = 0; j < Sk; j++) {
          let b = delta[j], s = start[j];
          if (j >= 1 && delta[j - 1] > b) { b = delta[j - 1]; s = start[j - 1]; }
          if (j >= 2 && sk[j] && delta[j - 2] > b) { b = delta[j - 2]; s = start[j - 2]; }
          if (j === 0 && b < 0) { b = 0; s = t; }
          nd[j] = b + em[eo + st[j]]; ns[j] = s;
        }
        for (let j = 0; j < Sk; j++) { delta[j] = nd[j]; start[j] = ns[j]; }
      }
      // max over the four final states, first maximum kept (as torch max(-1))
      let m = delta[last], a = last;
      for (let q = last + 1; q <= last + 3; q++) if (delta[q] > m) { m = delta[q]; a = q; }
      res[r * K + k] = m; rst[r * K + k] = start[a];
    }
  }
  return { res, rst };
}

// v3core.line_pairs: geo = [[panel name, bbox], ...] per line -> [[i, j], ...], j the nearest line below i in the
// same panel with enough x-overlap and a small vertical gap.
export function linePairs(geo) {
  const out = [];
  geo.forEach(([ima, a], i) => {
    const [ax0, ay0, ax1, ay1] = a, h = ay1 - ay0;
    let best = null;
    geo.forEach(([imb, b], j) => {
      if (j === i || imb !== ima) return;
      const [bx0, by0, bx1, by1] = b;
      if (by0 <= ay0) return;
      const gap = by0 - ay1;
      const ov = Math.min(ax1, bx1) - Math.max(ax0, bx0);
      if (-0.6 * h < gap && gap < 0.9 * h && ov > 0.3 * Math.min(ax1 - ax0, bx1 - bx0)) {
        if (best === null || by0 < geo[best][1][1]) best = j;
      }
    });
    if (best !== null) out.push([i, best]);
  });
  return out;
}

// v3core.split_best. lps, lens: per-line posteriors; snForms: Map sn -> forms.
// -> Map sn -> [score, i, j, t0 in line i, t1 in line j, form, k].
export function splitBest(lps, lens, pairs, snForms, c2i, C, hyCls) {
  const out = new Map();
  if (!pairs.length) return out;
  const ups = [...new Set(pairs.map(p => p[0]))].sort((a, b) => a - b);
  const los = [...new Set(pairs.map(p => p[1]))].sort((a, b) => a - b);
  const preS = new Set(), sufS = new Set(), plan = new Map();
  for (const [sn, fs] of snForms) {
    for (const f of fs) {
      const core = f.endsWith('ъ') ? f.slice(0, -1) : f;
      for (let k = MINP; k < core.length - MINP + 1; k++) {
        preS.add(f.slice(0, k));
        sufS.add(f.slice(k));
        if (!plan.has(sn)) plan.set(sn, []);
        plan.get(sn).push([f, k]);
      }
    }
  }
  const rev = s => Array.from(s).reverse().join('');
  const preL = [...preS].map(p => [p, extOf(p, c2i)]).filter(x => x[1]);
  const sufL = [...sufS].map(p => [p, extOf(rev(p), c2i)]).filter(x => x[1]);
  const windows = (ids, reverse) => {
    const wins = [], Tl = [];
    for (const li of ids) {
      const T = lens[li], lp = lps[li];
      let w;
      if (!reverse) w = lp.subarray(Math.max(0, T - WIN) * C, T * C);
      else {
        const n = Math.min(WIN, T);
        w = new Float32Array(n * C);
        for (let t = 0; t < n; t++) w.set(lp.subarray((n - 1 - t) * C, (n - t) * C), t * C);
      }
      wins.push(w); Tl.push(w.length / C);
    }
    return { wins, Tl };
  };
  const U = windows(ups, false), Lo = windows(los, true);
  const P = new Map(), Sx = new Map();
  if (preL.length) {
    const { res, rst } = anchored(U.wins, U.Tl, C, preL.map(x => x[1]), hyCls);
    const K = preL.length;
    preL.forEach(([p], k) => P.set(p, { sc: ups.map((_, r) => res[r * K + k]), st: ups.map((_, r) => rst[r * K + k]) }));
  }
  if (sufL.length) {
    const { res, rst } = anchored(Lo.wins, Lo.Tl, C, sufL.map(x => x[1]), hyCls);
    const K = sufL.length;
    sufL.forEach(([p], k) => Sx.set(p, { sc: los.map((_, r) => res[r * K + k]), st: los.map((_, r) => rst[r * K + k]) }));
  }
  const ui = new Map(ups.map((li, r) => [li, r])), lj = new Map(los.map((li, r) => [li, r]));
  const pi = pairs.map(([i]) => ui.get(i)), pj = pairs.map(([, j]) => lj.get(j));
  for (const [sn, pl] of plan) {
    let best = null;
    for (const [f, k] of pl) {
      const p = f.slice(0, k), q = f.slice(k);
      if (!P.has(p) || !Sx.has(q)) continue;
      const A = P.get(p), B = Sx.get(q);
      let n = 0, v = -Infinity;
      for (let r = 0; r < pairs.length; r++) {   // one value per line pair, first maximum kept (torch.argmax)
        const x = f32(A.sc[pi[r]] + B.sc[pj[r]]);
        if (x > v) { v = x; n = r; }
      }
      if (best === null || v > best[0]) {
        const [i, j] = pairs[n];
        const Ti = lens[i];
        const t0 = A.st[ui.get(i)] + Math.max(0, Ti - WIN);
        const t1 = Lo.Tl[lj.get(j)] - 1 - B.st[lj.get(j)];
        best = [v, i, j, t0, t1, f, k];
      }
    }
    if (best) out.set(sn, best);
  }
  return out;
}

// search.FastSearch.greedy: collapsed greedy reading of argmax ids, optionally only frames t0..t1.
export function greedy(ids, i2c, t0 = null, t1 = null) {
  let out = '', prev = -1;
  for (let t = 0; t < ids.length; t++) {
    const i = ids[t];
    if (t1 !== null && t > t1) break;
    if (i && i !== prev && (t0 === null || t >= t0)) out += i2c[i] ?? '';
    prev = i;
  }
  return out;
}

// ---------------------------------------------------------------- torch.topk(2) on the CPU, as built for Windows
// search.keyword_pass takes the best line with torch.topk(k=2) on a CPU tensor. With equal scores (two lines that
// both read the form exactly score 0.0) the line it returns is whatever std::nth_element (fewer than 128 lines) or
// std::partial_sort (128 or more) of the C++ library leaves in front. The program's Windows builds use the MSVC
// STL; its algorithms are repeated here so the same line wins a tie. (Linux builds use libstdc++ and may pick
// another of the tied lines: the program itself is not the same across systems on ties.)

const better = (x, y) => x[0] > y[0];   // the comparator of topk(largest=True): value only

function med3(a, f, m, l) {
  if (better(a[m], a[f])) [a[m], a[f]] = [a[f], a[m]];
  if (better(a[l], a[m])) {
    [a[l], a[m]] = [a[m], a[l]];
    if (better(a[m], a[f])) [a[m], a[f]] = [a[f], a[m]];
  }
}

function guessMedian(a, first, mid, last) {
  const count = last - first;
  if (40 < count) {   // Tukey's ninther
    const step = (count + 1) >> 3, two = step << 1;
    med3(a, first, first + step, first + two);
    med3(a, mid - step, mid, mid + step);
    med3(a, last - two, last - step, last);
    med3(a, first + step, mid, last - step);
  } else med3(a, first, mid, last);
}

function partitionByMedianGuess(a, first, last) {
  const swap = (i, j) => { const t = a[i]; a[i] = a[j]; a[j] = t; };
  const mid = first + ((last - first) >> 1);
  guessMedian(a, first, mid, last - 1);
  let pf = mid, pl = pf + 1;
  while (first < pf && !better(a[pf - 1], a[pf]) && !better(a[pf], a[pf - 1])) --pf;
  while (pl < last && !better(a[pl], a[pf]) && !better(a[pf], a[pl])) ++pl;
  let gf = pl, gl = pf;
  for (;;) {
    for (; gf < last; ++gf) {
      if (better(a[pf], a[gf])) continue;
      else if (better(a[gf], a[pf])) break;
      else if (pl !== gf) { swap(pl, gf); ++pl; } else ++pl;
    }
    for (; first < gl; --gl) {
      const gp = gl - 1;
      if (better(a[gp], a[pf])) continue;
      else if (better(a[pf], a[gp])) break;
      else if (--pf !== gp) swap(pf, gp);
    }
    if (gl === first && gf === last) return [pf, pl];
    if (gl === first) {
      if (pl !== gf) swap(pf, pl);
      ++pl;
      swap(pf, gf);
      ++pf; ++gf;
    } else if (gf === last) {
      if (--gl !== --pf) swap(gl, pf);
      swap(pf, --pl);
    } else {
      swap(gf, --gl);
      ++gf;
    }
  }
}

function insertionSort(a, first, last) {
  for (let mid = first + 1; mid < last; mid++) {
    const val = a[mid];
    if (better(val, a[first])) {
      for (let h = mid; h > first; h--) a[h] = a[h - 1];
      a[first] = val;
    } else {
      let hole = mid;
      for (let prev = hole - 1; better(val, a[prev]); hole = prev, prev--) a[hole] = a[prev];
      a[hole] = val;
    }
  }
}

function nthElement(a, nth, first = 0, last = a.length) {
  if (nth === last) return;
  while (32 < last - first) {
    const [m0, m1] = partitionByMedianGuess(a, first, last);
    if (m1 <= nth) first = m1;
    else if (m0 <= nth) return;
    else last = m0;
  }
  insertionSort(a, first, last);
}

function pushHeapByIndex(a, hole, top, val) {
  for (let idx = (hole - 1) >> 1; top < hole && better(a[idx], val); idx = (hole - 1) >> 1) {
    a[hole] = a[idx];
    hole = idx;
  }
  a[hole] = val;
}

function popHeapHoleByIndex(a, hole, bottom, val) {
  const top = hole;
  let idx = hole;
  const maxNonLeaf = (bottom - 1) >> 1;
  while (idx < maxNonLeaf) {
    idx = 2 * idx + 2;
    if (better(a[idx], a[idx - 1])) --idx;
    a[hole] = a[idx];
    hole = idx;
  }
  if (idx === maxNonLeaf && bottom % 2 === 0) {
    a[hole] = a[bottom - 1];
    hole = bottom - 1;
  }
  pushHeapByIndex(a, hole, top, val);
}

function partialSort(a, mid) {
  if (mid === 0) return;
  for (let hole = mid >> 1; hole > 0;) { --hole; popHeapHoleByIndex(a, hole, mid, a[hole]); }
  for (let nx = mid; nx < a.length; nx++) {
    if (better(a[nx], a[0])) {
      const val = a[nx];
      a[nx] = a[0];
      popHeapHoleByIndex(a, 0, mid, val);
    }
  }
  for (let last = mid; last >= 2; --last) {
    const l = last - 1, val = a[l];
    a[l] = a[0];
    popHeapHoleByIndex(a, 0, l, val);
  }
}

// -> [[value, index], ...] of the k best, in the order torch returns them (k = min(2, n)).
export function topkCpu(values, k) {
  const q = Array.from(values, (v, i) => [v, i]);
  const n = q.length;
  if (k === 0) return [];
  if (k * 64 <= n) partialSort(q, k);
  else {
    nthElement(q, k - 1);
    if (k - 1 > 1) insertionSort(q, 0, k - 1);   // std::sort of the first k-1 (a no-op for k = 2)
  }
  return q.slice(0, k);
}
