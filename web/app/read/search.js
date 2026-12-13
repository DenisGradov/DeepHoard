// The model-free part of one frame of the v3 search (deephoard/search.py, FastSearch.keyword_pass and run_frame):
// the keyword pass and its best / second-best line, split words, the e10 candidate texts with the reader's own
// greedy text as left context, the five-feature logistic, and the result row. The models are called by index.js;
// everything here is plain arithmetic on their outputs, so it can be tested in Node on Python's posteriors.

import { formsFor } from './forms.js';
import { FL, HY, extOf, viterbiLines, linePairs, splitBest, greedy, topkCpu } from './ctc.js';

export const cpLen = s => { let n = 0; for (const _ of s) n++; return n; };   // Python len()
const upperFirst = f => { const a = Array.from(f); return a.length ? a[0].toUpperCase() + a.slice(1).join('') : f; };
// Python str.rstrip() / strip(): Unicode whitespace
const PY_WS = '\\s\\u0085\\u001c-\\u001f';
const rstrip = s => s.replace(new RegExp(`[${PY_WS}]+$`, 'u'), '');
const strip = s => rstrip(s).replace(new RegExp(`^[${PY_WS}]+`, 'u'), '');

// Python round(x, n): round half to even on the exact binary value (toFixed alone rounds exact ties away from 0).
export function pyRound(x, n = 0) {
  if (!Number.isFinite(x)) return x;
  const s = Math.abs(x).toFixed(Math.min(100, n + 30));
  const dot = s.indexOf('.');
  const tail = s.slice(dot + 1 + n);
  if (tail[0] === '5' && /^50*$/.test(tail)) {   // an exact tie: keep the even neighbour
    const keep = s.slice(0, dot + 1 + n).replace(/\.$/, '');
    const lastDigit = +keep.replace('.', '').slice(-1);
    const down = Number(keep), step = 10 ** -n;
    const v = lastDigit % 2 === 0 ? down : Number((down + step).toFixed(n));
    return x < 0 ? -v : v;
  }
  const v = Number(Math.abs(x).toFixed(n));
  return x < 0 ? -v : (v === 0 ? 0 : v);
}

// textnorm.frame_of: panel file stem without the _L / _R / _F half-page suffix.
export const frameOf = image => image.replace(/^.*[\\/]/, '').replace(/\.[^.]*$/, '').replace(/_[LRF]$/, '');

export class FrameLogic {
  // chars: the CTC reader's class table (index = class id); tok: Tokenizer; weights: data/weights_v3.json;
  // opts: { newForms: false | true | 'lite' | 'full', split: true, givenNames: [] }
  constructor(chars, tok, weights, opts = {}) {
    this.i2c = chars;
    this.c2i = new Map();   // {char: id}, the last id wins on a repeated char, as Python's dict comprehension
    chars.forEach((c, i) => { if (c !== '') this.c2i.set(c, i); });
    this.C = chars.length;
    this.tok = tok;
    this.coef = weights.coef.map(Number);
    this.intercept = Number(weights.intercept);
    if (this.coef.length !== 5) throw new Error('weights: only the five-feature v3 logistic is supported');
    if ((weights.split_llr ?? 'stitch') !== 'stitch') throw new Error('weights: only split_llr "stitch" is supported');
    this.thr5 = Number(weights.threshold_5pct);
    this.thr2 = Number(weights.threshold_2pct);
    this.newForms = opts.newForms ?? false;
    this.split = opts.split ?? true;
    this.givenNames = opts.givenNames ?? [];
    this.hy = [...new Set([...HY].filter(c => this.c2i.has(c)).map(c => this.c2i.get(c)))].sort((a, b) => a - b);
    this._forms = new Map();
    this._kw = new Map();
  }

  forms(sn) {
    if (!this._forms.has(sn)) this._forms.set(sn, formsFor(sn, [], this.newForms, this.givenNames));
    return this._forms.get(sn);
  }

  kws(sns) {
    const out = [];
    for (const sn of sns) {
      if (!this._kw.has(sn)) this._kw.set(sn, this.forms(sn).map(f => [sn, f, extOf(f, this.c2i)]).filter(x => x[2]));
      out.push(...this._kw.get(sn));
    }
    return out;
  }

  // FastSearch.keyword_pass -> Map sn -> [best score, line, t0, t1, form, second-best line score]
  keywordPass(lps, lens, sns) {
    const kws = this.kws(sns);
    const L = lps.length, out = new Map();
    if (!kws.length) return out;
    const { end, t0, t1 } = viterbiLines(lps, lens, this.C, kws.map(k => k[2]));
    const K = kws.length, best = new Map();
    kws.forEach(([sn, f], j) => {
      let b = best.get(sn);
      if (!b) {
        b = { sc: new Float32Array(L), ta: new Int32Array(L), tb: new Int32Array(L), fs: new Array(L).fill(f) };
        for (let l = 0; l < L; l++) { b.sc[l] = end[l * K + j]; b.ta[l] = t0[l * K + j]; b.tb[l] = t1[l * K + j]; }
        best.set(sn, b);
        return;
      }
      for (let l = 0; l < L; l++) {
        const v = end[l * K + j];
        if (v > b.sc[l]) { b.sc[l] = v; b.ta[l] = t0[l * K + j]; b.tb[l] = t1[l * K + j]; b.fs[l] = f; }
      }
    });
    for (const [sn, b] of best) {
      const k = Math.min(2, L);
      const top = topkCpu(b.sc, k);
      const i = top[0][1];
      out.set(sn, [top[0][0], i, b.ta[i], b.tb[i], b.fs[i], k > 1 ? top[1][0] : FL]);
    }
    return out;
  }

  // FastSearch._pre: the greedy text left of the span (trimmed from the left until the tokens fit), plus a space.
  pre(row, ta, word) {
    let pre = ta > 0 ? rstrip(greedy(row, this.i2c, null, ta - 1)) : '';
    pre = pre ? pre + ' ' : '';
    while (this.tok.encode(pre + word, 1 << 30).ids.length > 90 && strip(pre).includes(' ')) pre = pre.slice(pre.indexOf(' ') + 1);
    return pre;
  }

  // Everything before e10. lps: per-line normalised posteriors; meta: [{ image, bbox, sx }] per line.
  // -> state for scoreRows, with `images` ({ kind: 'line', li } | { kind: 'stitch', i, j, xEnd }) and
  //    `items` ({ img, text, c0, c1 }) for e10.
  plan(lps, lens, meta, sns) {
    const spans = this.keywordPass(lps, lens, sns);
    let splits = new Map(), pairs = [];
    if (this.split) {
      pairs = linePairs(meta.map(m => [m.image, m.bbox]));
      if (pairs.length) {
        const snForms = new Map(sns.map(sn => [sn, this.forms(sn)]));
        splits = splitBest(lps, lens, pairs, snForms, this.c2i, this.C, this.hy);
      }
    }
    const top = new Map();
    for (const [sn, [v]] of spans) {
      const sp = splits.get(sn);
      top.set(sn, sp && sp[0] > v ? 'split' : 'single');
    }
    // argmax of every frame (first maximum, as torch.argmax)
    const ids = lps.map((lp, i) => {
      const T = lens[i], r = new Int32Array(T);
      for (let t = 0; t < T; t++) {
        let m = -Infinity, a = 0;
        for (let c = 0; c < this.C; c++) { const v = lp[t * this.C + c]; if (v > m) { m = v; a = c; } }
        r[t] = a;
      }
      return r;
    });
    const need = new Map(), extra = [], items = [];
    const lid = li => { if (!need.has(li)) need.set(li, need.size); return need.get(li); };
    for (const [sn, [v, li, ta, tb, f]] of spans) {
      if (top.get(sn) === 'single') {
        const sf = upperFirst(f);
        const pre = this.pre(ids[li], ta, sf);
        items.push({ sn, img: lid(li), text: pre + sf, c0: cpLen(pre), c1: cpLen(pre) + cpLen(sf) });
      } else {
        const [, i, j, a_, b_, fs] = splits.get(sn);
        const sf = upperFirst(fs);
        const pre = this.pre(ids[i], a_, sf);
        const mj = meta[j];
        const xEnd = mj.bbox[0] - 8 + (b_ + 1) * 8 * mj.sx;
        extra.push({ kind: 'stitch', i, j, xEnd });
        items.push({ sn, img: ['x', extra.length - 1], text: pre + sf, c0: cpLen(pre), c1: cpLen(pre) + cpLen(sf) });
      }
    }
    const keys = [...need.keys()];
    const images = [...keys.map(li => ({ kind: 'line', li })), ...extra];
    for (const it of items) if (Array.isArray(it.img)) it.img = keys.length + it.img[1];
    return { spans, splits, pairs, top, ids, images, items, meta, lens };
  }

  // The result of every surname from the plan and the summed surname-token log-probabilities of its items.
  // -> { sn: row } in the program's order and with its field names (runs/<film>.jsonl, without _li).
  scoreRows(st, llr) {
    const got = new Map();
    st.items.forEach((it, k) => got.set(it.sn, (got.get(it.sn) ?? 0) + llr[k]));
    const res = {};
    const g = (row, t0 = null, t1 = null) => greedy(row, this.i2c, t0, t1);
    for (const [sn, [v, li, ta, tb, f, v2]] of st.spans) {
      const kind = st.top.get(sn);
      const vLlr = got.get(sn) ?? 0;
      const sp = st.splits.get(sn);
      const scSplit = sp ? Math.max(FL, sp[0]) : FL;
      const c1 = Math.max(FL, v), c2 = Math.max(FL, v2), l = Math.max(FL, vLlr);
      const x = kind === 'split'
        ? [scSplit, l, scSplit, Math.min(scSplit - c1, 30.0), cpLen(sn)]
        : [c1, l, c1, Math.min(c1 - Math.max(c2, scSplit), 30.0), cpLen(sn)];
      let base = 0;
      for (let q = 0; q < 5; q++) base += x[q] * this.coef[q];
      base += this.intercept;
      const score = base;
      let r;
      if (kind === 'single') {
        const row = st.ids[li], m = st.meta[li];
        const textPre = ta > 0 ? g(row, null, ta - 1) : '';
        const textSpan = g(row, ta, tb);
        const x0 = m.bbox[0] - 8 + ta * 8 * m.sx;
        const x1 = m.bbox[0] - 8 + (tb + 1) * 8 * m.sx;
        r = { form: f, image: m.image, bbox: m.bbox, span_x: [pyRound(x0), pyRound(x1)], text: g(row),
          mark: [cpLen(textPre), cpLen(textPre) + cpLen(textSpan)] };
      } else {
        const [, i, j, a_, b_, fs, k] = sp;
        const mi = st.meta[i], mj = st.meta[j];
        const ri = st.ids[i], rj = st.ids[j];
        const textPre = a_ > 0 ? g(ri, null, a_ - 1) : '';
        const ti = g(ri), tj = g(rj), hj = g(rj, null, b_);
        const x0 = mi.bbox[0] - 8 + a_ * 8 * mi.sx;
        const bb = [Math.min(mi.bbox[0], mj.bbox[0]), mi.bbox[1], Math.max(mi.bbox[2], mj.bbox[2]), mj.bbox[3]];
        r = { form: `${fs.slice(0, k)}-|${fs.slice(k)}`, image: mi.image, bbox: bb, span_x: [pyRound(x0), mi.bbox[2]],
          text: ti + ' | ' + tj, mark: [cpLen(textPre), cpLen(ti) + 3 + cpLen(hj)],
          split: { bbox_i: mi.bbox, bbox_j: mj.bbox, k } };
      }
      Object.assign(r, { score: pyRound(score, 4), score_base: pyRound(base, 4), crnn: pyRound(x[0], 3), crnn2: pyRound(c2, 3),
        crnn_single: pyRound(v, 3), crnn_split: sp ? pyRound(sp[0], 3) : null, llr: pyRound(vLlr, 3), top: kind });
      res[sn] = r;
    }
    return res;
  }
}

