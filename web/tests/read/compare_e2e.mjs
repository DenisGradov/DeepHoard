// Stage-by-stage and end-to-end comparison of the browser runs (out/e2e_<set>.json, made by run_browser.mjs) with
// Python. References:
//   program  rows of `python -m deephoard.search --no-bind --no-profile` (CUDA: CTC reader with TF32 convolutions,
//            e10 in bf16): what a user of the program gets
//   bf16     the same program code run by make_fixtures.py with TF32 off (CTC reader in true fp32, e10 bf16)
//   fp32     the bf16 reference with e10 replaced by torch fp32 (no autocast, no TF32): the numerically exact target
//   node web/tests/read/compare_e2e.mjs [exact] [compact]
import fs from 'node:fs';
import path from 'node:path';
import { FX, REF, REPO, STAGES, readJson, readJsonl, readF32, stats, fmt, modelsDir } from './common.mjs';
import { Tokenizer } from '../../app/read/tokenizer.js';
import { FrameLogic } from '../../app/read/search.js';

const weights = readJson(path.join(REPO, 'data', 'weights_v3.json'));
const T5 = weights.threshold_5pct, T2 = weights.threshold_2pct;
const logic = new FrameLogic(readJson(path.join(modelsDir(), 'crnn_chars.json')), new Tokenizer(readJson(path.join(REPO, 'models', 'e10', 'tokenizer.json'))), weights);
const frames = readJson(path.join(FX, 'frames.json'));
const key = r => `${r.job}/${r.frame}`;
const program = new Map(readJsonl(path.join(REF, 'rows_program.jsonl')).map(r => [key(r), r.q]));
const bf16 = new Map(readJsonl(path.join(REF, 'rows_dump.jsonl')).map(r => [key(r), r.q]));
const fp32 = new Map(), stagesOf = new Map();
for (const fr of frames) {
  const st = readJson(path.join(STAGES, `${fr.id.replace('/', '__')}.json`));
  stagesOf.set(fr.id, st);
  const Z = readF32(path.join(STAGES, `${fr.id.replace('/', '__')}.Z.f32`)), [, T, C] = st.Z_shape;
  const plan = logic.plan(st.lens.map((n, i) => Z.subarray(i * T * C, i * T * C + n * C)), st.lens, st.meta, st.sns);
  fp32.set(fr.id, logic.scoreRows(plan, st.llr_fp32));
}
const span = r => JSON.stringify([r.bbox, r.form, r.span_x, r.top]);

function compareRows(name, A, B) {
  const d = [], flips = [];
  let n = 0, same = 0;
  for (const [id, qa] of A) {
    const qb = B.get(id);
    if (!qb) continue;
    for (const sn of Object.keys(qa)) {
      const a = qa[sn], b = qb[sn];
      if (!b) continue;
      n++;
      d.push(a.score - b.score);
      if (span(a) === span(b)) same++;
      for (const [t, tn] of [[T5, '5 %'], [T2, '2 %']]) {
        if ((a.score >= t) !== (b.score >= t)) flips.push(`${tn}: ${id} ${sn.length} letters ${fmt(b.score, 3)} -> ${fmt(a.score, 3)}`);
      }
    }
  }
  const s = stats(d);
  let near = Infinity;
  for (const [id, qb] of B) for (const b of Object.values(qb)) near = Math.min(near, Math.abs(b.score - T5), Math.abs(b.score - T2));
  console.log(`  vs ${name.padEnd(8)} pairs ${n}, page score diff max ${fmt(s.max)} mean ${fmt(s.mean)}, same line+span+form ${same}/${n}, threshold side changes ${flips.length} (closest reference score to a threshold: ${fmt(near, 3)})`);
  for (const f of flips) console.log(`      ${f}`);
  return { n, max: s.max, mean: s.mean, same, flips };
}

console.log('Python references against each other (the noise floor):');
compareRows('fp32', bf16, fp32);
process.stdout.write('  program'); compareRows('bf16', program, bf16);
process.stdout.write('  program'); compareRows('fp32', program, fp32);

const sets = process.argv.slice(2).length ? process.argv.slice(2) : ['exact', 'compact'];
for (const set of sets) {
  const f = path.join(FX, 'out', `e2e_${set}.json`);
  if (!fs.existsSync(f)) { console.log(`\n${set}: no result (${f})`); continue; }
  const R = readJson(f);
  console.log(`\n=== ${set}: ${R.files.encoder} + ${R.files.decoder}  (${R.adapter?.vendor} ${R.adapter?.architecture}, isolated ${R.isolated}, errors ${R.errors.length})`);
  for (const e of R.errors) console.log('  ERROR', e.slice(0, 500));
  // CTC reader
  const ctc = R.frames.filter(x => x.ctc);
  const am = ctc.reduce((s, x) => s + x.ctc.argmax_same, 0), an = ctc.reduce((s, x) => s + x.ctc.frames, 0);
  console.log(`  CTC posteriors (WASM vs CUDA fp32): max abs diff ${fmt(Math.max(...ctc.map(x => x.ctc.max_abs)))} over ${ctc.length} frames, lengths same ${ctc.every(x => x.ctc.lens_same)}, argmax same ${am}/${an} time steps`);
  // e10 candidates and LLRs
  let itemsSame = 0, nItems = 0;
  const dB = [], dF = [];
  for (const x of R.frames) {
    const st = stagesOf.get(x.id);
    nItems += st.items.length;
    if (JSON.stringify(x.items) !== JSON.stringify(st.items)) continue;
    itemsSame += st.items.length;
    x.llr.forEach((v, k) => { dB.push(v - st.llr_bf16[k]); dF.push(v - st.llr_fp32[k]); });
  }
  const sB = stats(dB), sF = stats(dF);
  console.log(`  e10 candidates identical to Python's: ${itemsSame}/${nItems}; LLR diff vs torch fp32: max ${fmt(sF.max)} mean ${fmt(sF.mean)}; vs bf16 (program): max ${fmt(sB.max)} mean ${fmt(sB.mean)}`);
  // end to end
  const web = new Map(R.frames.map(x => [x.id, x.row.q]));
  for (const [nm, ref] of [['program', program], ['bf16', bf16], ['fp32', fp32]]) compareRows(nm, web, ref);
  // keys and fields
  const fieldDiff = new Map();
  for (const [id, q] of web) for (const [sn, a] of Object.entries(q)) {
    const b = bf16.get(id)?.[sn];
    if (!b) { fieldDiff.set('missing', (fieldDiff.get('missing') || 0) + 1); continue; }
    for (const k of new Set([...Object.keys(a), ...Object.keys(b)])) if (JSON.stringify(a[k]) !== JSON.stringify(b[k])) fieldDiff.set(k, (fieldDiff.get(k) || 0) + 1);
  }
  console.log(`  fields that differ from the bf16 reference (count of pairs): ${JSON.stringify(Object.fromEntries(fieldDiff))}`);
  // timing, second pass (shapes compiled)
  const keys = ['image', 'ctc', 'keyword', 'e10_image', 'e10_encoder', 'e10_decoder', 'total', 'wall'];
  const t2 = R.frames.map(x => x.times2).filter(Boolean);
  const mean = k => t2.reduce((s, x) => s + (x[k] || 0), 0) / t2.length;
  const lines = R.frames.reduce((s, x) => s + x.row.n_lines, 0) / R.frames.length;
  console.log(`  time per frame, second pass, ms (${t2.length} frames, ${lines.toFixed(0)} lines, ${Object.keys(R.frames[0].row.q).length} surnames): ` +
    keys.map(k => `${k} ${mean(k).toFixed(0)}`).join(', ') + `; reader created in ${(R.create_ms / 1000).toFixed(1)} s`);
  const big = R.frames.filter(x => x.row.n_lines >= 60 && x.times2);
  if (big.length) {
    const mb = k => big.reduce((s, x) => s + (x.times2[k] || 0), 0) / big.length;
    console.log(`  time per two-page frame (${big.length} frames with >= 60 lines, ${(big.reduce((s, x) => s + x.row.n_lines, 0) / big.length).toFixed(0)} lines): ` + keys.map(k => `${k} ${mb(k).toFixed(0)}`).join(', '));
  }
  const t1 = R.frames.map(x => x.times1);
  console.log(`  first pass (shader compile on new shapes): total ${(t1.reduce((s, x) => s + x.wall, 0) / t1.length).toFixed(0)} ms per frame`);
}
