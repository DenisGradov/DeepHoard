// Surname normalisation and keyword forms: deephoard/textnorm.py (nrm, forms), deephoard/forms.py (new_forms,
// new_forms_lite) and the form helpers of deephoard/v3core.py (nrm_word, with_hard_sign, forms_for).
// Python's set + sorted() is repeated with a Set and a code-point sort, so the lists come out in the same order
// (the order decides ties in the keyword pass).

const VOW = new Set('аеиоуыэюя');
const MODERN = { 'ѣ': 'е', 'і': 'и', 'ї': 'и', 'ѳ': 'ф', 'ѵ': 'и', 'ё': 'е', 'є': 'е', 'ґ': 'г' };

// Python sorts str by code point; JS sort() compares UTF-16 units, which differs only above U+FFFF.
export function pySorted(arr) {
  return [...arr].sort((a, b) => {
    const A = Array.from(a), B = Array.from(b);
    const n = Math.min(A.length, B.length);
    for (let i = 0; i < n; i++) {
      const d = A[i].codePointAt(0) - B[i].codePointAt(0);
      if (d) return d;
    }
    return A.length - B.length;
  });
}

// Python str.lower() for the letters that occur here; toLowerCase() agrees on Cyrillic and Latin.
const lower = s => s.toLowerCase();

// textnorm.nrm: lower case, modern letters, no final ъ.
export function nrm(w) {
  w = Array.from(lower(w)).map(c => MODERN[c] ?? c).join('');
  return w.endsWith('ъ') ? w.slice(0, -1) : w;
}

// v3core.nrm_word: as nrm, and everything outside а-я dropped.
export function nrmWord(w) {
  w = lower(w).replace(/ё/g, 'е').replace(/є/g, 'е').replace(/ґ/g, 'г').replace(/ѣ/g, 'е').replace(/і/g, 'и').replace(/ї/g, 'и').replace(/ѳ/g, 'ф').replace(/ѵ/g, 'и');
  w = w.replace(/[^а-я]/g, '');
  return w.endsWith('ъ') ? w.slice(0, -1) : w;
}

const last = t => t[t.length - 1];

// textnorm.forms: case forms of an indexed name word (returned unsorted in Python: callers sort).
export function oldForms(t) {
  const out = new Set([t]);
  const add = (base, ends) => { for (const s of ends) out.add(base + s); };
  if (!VOW.has(last(t)) && !'йь'.includes(last(t))) add(t, ['а', 'у', 'ом', 'ым', 'е', 'ы', 'ой', 'ою', 'ых']);
  if (t.endsWith('а')) add(t.slice(0, -1), ['ы', 'у', 'ой', 'ою', 'е', 'и']);
  if (t.endsWith('я')) add(t.slice(0, -1), ['и', 'ю', 'ей', 'ею', 'е']);
  if (t.endsWith('ий')) add(t.slice(0, -2), ['ия', 'ию', 'ием', 'ии', 'ого', 'аго', 'ому']);
  else if (t.endsWith('й')) add(t.slice(0, -1), ['я', 'ю', 'ем']);
  if (t.endsWith('ь')) add(t.slice(0, -1), ['я', 'ю', 'ем', 'и']);
  if (t.endsWith('о')) add(t.slice(0, -1), ['а', 'у', 'ы']);
  return [...out];
}

// ---------------------------------------------------------------- forms.py (only used with newForms on)

const CONS_CASES = ['', 'а', 'у', 'ом', 'ым', 'е', 'ы', 'ой', 'ою', 'ых', 'ым', 'ов'];
const FEM_A = ['а', 'ы', 'у', 'ой', 'ою', 'е', 'и'];
const ADJ_M = ['ий', 'ый', 'ой', 'ого', 'аго', 'ому', 'ым', 'им', 'ом', 'ем', 'ия', 'ию', 'ии', 'ием', 'ей'];
const ADJ_F = ['ая', 'ой', 'ою', 'ую', 'ей', 'ея', 'ые'];
const endsAny = (t, es) => es.some(e => t.endsWith(e));

function bases(t) {
  const out = new Map();
  const add = (k, st) => out.set(k + '\u0000' + st, [k, st]);
  add('raw', t);
  if (t.length < 3) return [...out.values()];
  for (const e of ['ская', 'цкая', 'ская']) if (t.endsWith(e)) add('adj', t.slice(0, -2));
  for (const e of ['ий', 'ый', 'ой', 'ая', 'яя', 'ия']) if (t.endsWith(e) && t.length > 4) add('adj', t.slice(0, -2));
  if (t.endsWith('ий') || t.endsWith('ия')) add('adj', t.slice(0, -2));
  for (const e of ['ова', 'ева', 'ёва', 'ина', 'ына']) {
    if (!t.endsWith(e)) continue;
    add('c', t.slice(0, -1));
    const st = t.slice(0, -3);
    if (st.length >= 3) {
      if (st.endsWith('енк') || st.endsWith('нк') || st.endsWith('чк')) add('o', st);
      else add('c', st);
      if (st.endsWith('и') && st.length >= 4) add('adj', st.slice(0, -1));
      if (st.endsWith('ь') || st.endsWith('й')) add('c', st);
    }
  }
  if (t.endsWith('ячка')) add('c', t.slice(0, -4) + 'як');
  else if (t.endsWith('ичка')) add('c', t.slice(0, -4) + 'ик');
  if (t.endsWith('а') && !endsAny(t, ['ая', 'ова', 'ева', 'ина', 'ына'])) { add('c', t.slice(0, -1)); add('fa', t.slice(0, -1)); }
  if (t.endsWith('ия') || t.endsWith('ья')) add('adj', t.slice(0, -2));
  if (!VOW.has(last(t)) && !'йь'.includes(last(t))) {
    add('c', t);
    if (endsAny(t, ['ов', 'ев', 'ин', 'ын'])) add('fa', t);
  }
  if (t.endsWith('ь')) add('c', t);
  if (t.endsWith('о')) add('o', t.slice(0, -1));
  if (t.endsWith('й') && !endsAny(t, ['ий', 'ый', 'ой'])) add('c', t);
  return [...out.values()];
}

function expand(kind, st) {
  if (kind === 'raw') return [st];
  if (kind === 'c') {
    if (st.endsWith('ь')) { const b = st.slice(0, -1); return [st, b + 'я', b + 'ю', b + 'ем', b + 'и', b + 'ей']; }
    if (st.endsWith('й')) { const b = st.slice(0, -1); return [st, b + 'я', b + 'ю', b + 'ем']; }
    return CONS_CASES.map(e => st + e);
  }
  if (kind === 'fa') return FEM_A.map(e => st + e);
  if (kind === 'adj') return [...ADJ_M, ...ADJ_F].map(e => st + e);
  if (kind === 'o') return ['о', 'а', 'у', 'ы', 'ой', 'ою', 'ом'].map(e => st + e);
  return [];
}

const len = s => Array.from(s).length;

export function newForms(t) {
  const out = new Set(oldForms(t));
  for (const [k, st] of bases(t)) for (const f of expand(k, st)) out.add(f);
  return pySorted([...out].filter(f => len(f) >= 3));
}

// givenNames: the optional list of config.GIVEN_NAMES (data/given_names.json; absent in the repository, so empty).
export function givenNameForms(givenNames = []) {
  const gn = new Set();
  for (const n of givenNames) {
    for (const f of oldForms(n)) gn.add(f);
    for (const e of ['а', 'у', 'ом', 'е', 'ы', 'я', 'ю', 'ем', 'ой', 'ою', 'и']) gn.add(n + e);
    if (endsAny(n, ['ий', 'ия'])) for (const e of ['ий', 'ия', 'ию', 'ии', 'ием', 'ей']) gn.add(n.slice(0, -2) + e);
  }
  return gn;
}

export function newFormsLite(t, givenNames = []) {
  const old = new Set(oldForms(t));
  const out = new Set(old);
  for (const [k, st] of bases(t)) {
    if (k === 'c' && ['ова', 'ева', 'ёва', 'ина', 'ына'].some(e => t === st + e)) continue; // bare stem
    for (const f of expand(k, st)) out.add(f);
  }
  const gn = givenNameForms(givenNames);
  return pySorted([...out].filter(f => len(f) >= 3 && (old.has(f) || !gn.has(f))));
}

// ---------------------------------------------------------------- v3core

export function withHardSign(fs) {
  const out = new Set();
  for (const f of fs) {
    if (len(f) < 2) continue;
    out.add(f);
    const c = last(f);
    if (!VOW.has(c) && !'йь'.includes(c)) out.add(f + 'ъ');
  }
  return pySorted([...out]);
}

// newForms: false = the v2 forms (the program's default), true / 'lite' = new_forms_lite, 'full' = new_forms.
export function formsFor(sn, variants = [], newF = false, givenNames = []) {
  const fn = !newF ? oldForms : (newF === 'full' ? newForms : t => newFormsLite(t, givenNames));
  const fs = new Set(fn(sn));
  for (let v of variants) {
    v = nrmWord(v);
    if (v) for (const f of fn(v)) fs.add(f);
  }
  return withHardSign(fs);
}
