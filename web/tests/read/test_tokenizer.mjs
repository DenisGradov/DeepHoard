// Tokenizer ids and offsets against the Python `tokenizers` output (every e10 text of the reference run, every
// greedy line text, a few made-up texts with pre-reform letters, and one padded, truncated batch).
//   node web/tests/read/test_tokenizer.mjs
import path from 'node:path';
import { REF, REPO, readJson, check, done } from './common.mjs';
import { Tokenizer } from '../../app/read/tokenizer.js';

const tok = new Tokenizer(readJson(path.join(REPO, 'models', 'e10', 'tokenizer.json')));
const ref = readJson(path.join(REF, 'tokenizer.json'));
const eq = (a, b) => JSON.stringify(a) === JSON.stringify(b);
let badIds = 0, badOff = 0;
const t0 = performance.now();
for (const r of ref.single) {
  const g = tok.encode(r.text);
  if (!eq(g.ids, r.ids)) { badIds++; if (badIds < 5) console.log('  ids differ:', JSON.stringify(r.text), g.ids.slice(0, 12), r.ids.slice(0, 12)); }
  else if (!eq(g.offsets, r.offsets)) { badOff++; if (badOff < 5) console.log('  offsets differ:', JSON.stringify(r.text), JSON.stringify(g.offsets), JSON.stringify(r.offsets)); }
}
const ms = performance.now() - t0;
check(badIds === 0, `token ids: ${ref.single.length - badIds}/${ref.single.length} texts identical`);
check(badOff === 0, `offsets: ${ref.single.length - badIds - badOff}/${ref.single.length - badIds} texts identical`);
const b = tok.encodeBatch(ref.batch.texts);
check(eq(b.ids, ref.batch.ids) && eq(b.mask, ref.batch.attention_mask) && eq(b.offsets, ref.batch.offsets),
  `padded batch with truncation to 96 tokens identical (lengths ${b.ids.map(r => r.length)})`);
console.log(`time: ${(ms / ref.single.length).toFixed(3)} ms per text (cold cache)`);
done();
