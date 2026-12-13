// The model-free frame logic on Python's own CTC posteriors and e10 LLRs: keyword pass (scores, spans, best and
// second-best line, chosen form), line pairs, split words, the greedy texts, the e10 candidate texts and their
// surname character spans, the image list, and finally the result rows, which must equal Python's to the last digit.
//   node web/tests/read/test_logic.mjs
import fs from 'node:fs';
import path from 'node:path';
import { FX, REF, REPO, STAGES, readJson, readJsonl, readF32, check, done, modelsDir } from './common.mjs';
import { Tokenizer } from '../../app/read/tokenizer.js';
import { FrameLogic } from '../../app/read/search.js';

const chars = readJson(path.join(modelsDir(), 'crnn_chars.json'));
const tok = new Tokenizer(readJson(path.join(REPO, 'models', 'e10', 'tokenizer.json')));
const weights = readJson(path.join(REPO, 'data', 'weights_v3.json'));
const logic = new FrameLogic(chars, tok, weights);
const frames = readJson(path.join(FX, 'frames.json'));
const rows = new Map(readJsonl(path.join(REF, 'rows_dump.jsonl')).map(r => [`${r.job}/${r.frame}`, r]));
const eq = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const c = { frames: 0, spans: 0, spansBad: 0, spanScoreMax: 0, pairsBad: 0, splits: 0, splitsBad: 0, greedyBad: 0,
  items: 0, itemsBad: 0, rows: 0, rowsBad: 0 };
const tKw = [], tPlan = [];
for (const fr of frames) {
  const fid = fr.id.replace('/', '__');
  const st = readJson(path.join(STAGES, `${fid}.json`));
  const zf = path.join(STAGES, `${fid}.Z.f32`);
  if (!st.Z_saved || !fs.existsSync(zf)) continue;
  c.frames++;
  const Z = readF32(zf), [L, T, C] = st.Z_shape;
  const lps = st.lens.map((n, i) => Z.subarray(i * T * C, i * T * C + n * C));
  const t0 = performance.now();
  const plan = logic.plan(lps, st.lens, st.meta, st.sns);
  tPlan.push(performance.now() - t0);
  // keyword pass
  for (const [sn, ref] of Object.entries(st.spans)) {
    c.spans++;
    const g = plan.spans.get(sn);
    c.spanScoreMax = Math.max(c.spanScoreMax, Math.abs(g[0] - ref[0]), Math.abs(g[5] - ref[5]));
    if (!eq(g, ref)) { c.spansBad++; console.log('  span differs', fr.id, sn, JSON.stringify(g), JSON.stringify(ref)); }
  }
  if (!eq(plan.pairs, st.pairs)) c.pairsBad++;
  for (const [sn, ref] of Object.entries(st.splits)) {
    c.splits++;
    const g = plan.splits.get(sn);
    if (!eq(g, ref)) { c.splitsBad++; console.log('  split differs', fr.id, sn, JSON.stringify(g), JSON.stringify(ref)); }
  }
  plan.ids.forEach((r, i) => { if (!eq(Array.from(r), st.argmax[i])) c.greedyBad++; });
  // e10 candidates
  const items = plan.items.map(it => [it.img, it.text, it.c0, it.c1]);
  c.items += st.items.length;
  if (!eq(items, st.items)) { c.itemsBad++; console.log('  items differ', fr.id, JSON.stringify(items).slice(0, 300), JSON.stringify(st.items).slice(0, 300)); }
  // rows with Python's LLRs
  const res = logic.scoreRows(plan, st.llr_bf16);
  const ref = rows.get(fr.id).q;
  for (const sn of Object.keys(ref)) {
    c.rows++;
    if (!eq(res[sn], ref[sn])) { c.rowsBad++; console.log('  row differs', fr.id, sn, JSON.stringify(res[sn]), JSON.stringify(ref[sn])); }
  }
  if (!eq(Object.keys(res), Object.keys(ref))) { c.rowsBad++; console.log('  row keys differ', fr.id); }
}
check(c.frames > 0, `${c.frames} frames with Python posteriors`);
check(c.spansBad === 0, `keyword pass: ${c.spans - c.spansBad}/${c.spans} (frame, surname) results identical [score, line, t0, t1, form, second score] (max score diff ${c.spanScoreMax})`);
check(c.pairsBad === 0, `line pairs identical on every frame`);
check(c.splitsBad === 0, `split words: ${c.splits - c.splitsBad}/${c.splits} identical [score, i, j, t0, t1, form, k]`);
check(c.greedyBad === 0, `argmax / greedy ids identical on every line`);
check(c.itemsBad === 0, `e10 candidates (image, text with context, surname chars): ${c.items} items, ${c.frames - c.itemsBad}/${c.frames} frames identical`);
check(c.rowsBad === 0, `result rows with Python's LLRs: ${c.rows - c.rowsBad}/${c.rows} identical in every field`);
const mean = a => a.reduce((s, x) => s + x, 0) / a.length;
console.log(`time: keyword pass + split words + candidates ${mean(tPlan).toFixed(0)} ms per frame (Node, one thread, ${readJson(path.join(FX, 'queries.json')).length} surnames)`);
done();
