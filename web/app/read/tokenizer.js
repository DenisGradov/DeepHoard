// The e10 tokenizer (models/e10/tokenizer.json: a byte-level BPE of ruRoberta, RobertaProcessing with trimmed
// offsets) with the character offsets the Python `tokenizers` library returns. Offsets count code points, as
// Python's len() does: Engine.score compares them with the character positions of the surname in the text.
//
// Written here instead of taking @huggingface/transformers: the engine needs one fixed tokenizer, about 150 lines
// do it, and the library would add a large download and its own runtime to the page.

// GPT-2's byte -> printable character table.
function bytesToUnicode() {
  const bs = [];
  for (let b = 33; b <= 126; b++) bs.push(b);
  for (let b = 161; b <= 172; b++) bs.push(b);
  for (let b = 174; b <= 255; b++) bs.push(b);
  const cs = [...bs];
  let n = 0;
  for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n); n++; }
  const out = new Array(256);
  bs.forEach((b, i) => { out[b] = String.fromCodePoint(cs[i]); });
  return out;
}
const BYTE_CHAR = bytesToUnicode();
const SPACE_CHAR = BYTE_CHAR[32];   // 'Ġ'

// The ByteLevel split of `tokenizers` (Oniguruma). \s is spelled out as Unicode White_Space, which is what
// Oniguruma's \s means; JavaScript's \s differs in U+0085 and U+FEFF.
const WS = '\\t\\n\\v\\f\\r \\u0085\\u00a0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000';
const SPLIT = new RegExp(`'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^${WS}\\p{L}\\p{N}]+|[${WS}]+(?![^${WS}])|[${WS}]+`, 'gu');
const enc = new TextEncoder();

export class Tokenizer {
  // json: the parsed tokenizer.json
  constructor(json) {
    const m = json.model;
    this.vocab = new Map(Object.entries(m.vocab));
    this.ranks = new Map();
    m.merges.forEach((p, i) => {
      const [a, b] = Array.isArray(p) ? p : p.split(' ');
      this.ranks.set(a + '\u0000' + b, i);
    });
    const pp = json.post_processor || {};
    this.cls = pp.cls ? pp.cls[1] : 1;
    this.sep = pp.sep ? pp.sep[1] : 2;
    this.trim = pp.trim_offsets !== false;
    this.maxLength = (json.truncation && json.truncation.max_length) || 96;
    this.padId = (json.padding && json.padding.pad_id) ?? 0;
    this.cache = new Map();
  }

  // BPE of one pre-token: symbols are runs of the byte characters; the pair with the lowest merge rank is merged
  // first, leftmost on equal rank (what the priority queue of `tokenizers` does). -> [[token, byteStart, byteEnd]]
  bpe(chars) {
    const key = chars.join('');
    const hit = this.cache.get(key);
    if (hit) return hit;
    let sym = chars.map((c, i) => [c, i, i + 1]);
    for (;;) {
      let best = -1, bestRank = Infinity;
      for (let i = 0; i + 1 < sym.length; i++) {
        const r = this.ranks.get(sym[i][0] + '\u0000' + sym[i + 1][0]);
        if (r !== undefined && r < bestRank) { bestRank = r; best = i; }
      }
      if (best < 0) break;
      const a = sym[best], b = sym[best + 1];
      sym.splice(best, 2, [a[0] + b[0], a[1], b[2]]);
    }
    if (this.cache.size > 50000) this.cache.clear();
    this.cache.set(key, sym);
    return sym;
  }

  // One text -> { ids, offsets } with <s> ... </s>, truncated to maxLength tokens (right side, as the Python call
  // with truncation=True, max_length=96).
  encode(text, maxLength = this.maxLength) {
    const cps = Array.from(text);
    // code-point index of every UTF-16 unit start, to turn regex match positions into code points
    const cpAt = new Int32Array(text.length + 1);
    { let k = 0; for (let u = 0; u < text.length; k++) { const c = text.codePointAt(u); const w = c > 0xffff ? 2 : 1; for (let j = 0; j < w; j++) cpAt[u + j] = k; u += w; } cpAt[text.length] = cps.length; }
    const ids = [this.cls], offsets = [[0, 0]];
    for (const m of text.matchAll(SPLIT)) {
      const piece = m[0], cp0 = cpAt[m.index];
      const chars = [], src = [];
      let k = 0;
      for (const ch of piece) {
        for (const b of enc.encode(ch)) { chars.push(BYTE_CHAR[b]); src.push(cp0 + k); }
        k++;
      }
      for (const [tok, b0, b1] of this.bpe(chars)) {
        const id = this.vocab.get(tok);
        if (id === undefined) throw new Error(`token not in vocabulary: ${tok}`);
        let s = src[b0], e = src[b1 - 1] + 1;
        if (this.trim) {
          const t = Array.from(tok);
          let lead = 0; while (lead < t.length && t[lead] === SPACE_CHAR) lead++;
          let trail = 0; while (trail < t.length && t[t.length - 1 - trail] === SPACE_CHAR) trail++;
          if (lead > 0) s = Math.min(s + lead, e);
          if (trail > 0 && e >= trail) e = Math.max(e - trail, s);
        }
        ids.push(id); offsets.push([s, e]);
      }
    }
    if (ids.length > maxLength - 1) { ids.length = maxLength - 1; offsets.length = maxLength - 1; }
    ids.push(this.sep); offsets.push([0, 0]);
    return { ids, offsets };
  }

  // A batch padded on the right to the longest row (padding=True). -> { ids: [[...]], offsets, mask, L }
  encodeBatch(texts, maxLength = this.maxLength) {
    const rows = texts.map(t => this.encode(t, maxLength));
    const L = Math.max(...rows.map(r => r.ids.length));
    return {
      L,
      ids: rows.map(r => [...r.ids, ...new Array(L - r.ids.length).fill(this.padId)]),
      offsets: rows.map(r => [...r.offsets, ...new Array(L - r.offsets.length).fill(null).map(() => [0, 0])]),
      mask: rows.map(r => [...new Array(r.ids.length).fill(1), ...new Array(L - r.ids.length).fill(0)]),
    };
  }
}
