// Surname forms (textnorm, forms.py, v3core.forms_for) and the topk tie-break against Python.
//   node web/tests/read/test_forms.mjs
import path from 'node:path';
import fs from 'node:fs';
import { REF, readJson, check, done } from './common.mjs';
import { nrm, formsFor, oldForms, newForms, newFormsLite, pySorted } from '../../app/read/forms.js';
import { topkCpu } from '../../app/read/ctc.js';

const ref = readJson(path.join(REF, 'forms.json'));
let bad = 0, n = 0;
const eq = (a, b) => JSON.stringify(a) === JSON.stringify(b);
for (const [q, r] of Object.entries(ref)) {
  const sn = nrm(q);
  const got = {
    sn, forms_v3: formsFor(sn), textnorm: sn ? pySorted(oldForms(sn)) : [], new_forms: sn ? newForms(sn) : [],
    new_forms_lite: sn ? newFormsLite(sn) : [], forms_lite: formsFor(sn, [], true), forms_full: formsFor(sn, [], 'full'),
    with_variants: formsFor(sn, ['Петровъ', 'Іванъ']),
  };
  for (const k of Object.keys(r)) {
    n++;
    if (!eq(got[k], r[k])) { bad++; console.log('  differs', q, k, JSON.stringify(got[k]).slice(0, 200), 'vs', JSON.stringify(r[k]).slice(0, 200)); }
  }
}
check(bad === 0, `forms: ${n - bad}/${n} lists identical (${Object.keys(ref).length} surnames, 7 kinds each)`);

const tk = path.join(REF, 'topk.json');
if (fs.existsSync(tk)) {
  const cases = readJson(tk);
  let wrong = 0;
  for (const c of cases) {
    const got = topkCpu(Float32Array.from(c.v), Math.min(2, c.v.length));
    if (!eq(got.map(x => x[1]), c.idx)) wrong++;
  }
  check(wrong === 0, `topk(2) ties: ${cases.length - wrong}/${cases.length} index pairs identical to torch (CPU, Windows build)`);
}
done();
