// What the web version keeps in the visitor's browser (IndexedDB 'deephoard-web'):
//   kv      settings: surnames (the text as typed), set, thresholds, filters, the last folder handle
//   frames  one record per read frame: { fid, book, path, size, mtime, set, row, geom, at }
//           fid = book + path + size + mtime, so the same scan is recognised when its folder is picked again
//           row = the program's runs/<film>.jsonl line: { frame, n_lines, q: { <surname>: {...} } }
//   crops   { key: fid + '\n' + surname, blob, box } small pictures of the found lines (finds only)

const NAME = 'deephoard-web';
let dbp = null;

function req(r) { return new Promise((ok, no) => { r.onsuccess = () => ok(r.result); r.onerror = () => no(r.error); }); }

export function open() {
  if (dbp) return dbp;
  dbp = new Promise((ok, no) => {
    const r = indexedDB.open(NAME, 1);
    r.onupgradeneeded = () => {
      const d = r.result;
      d.createObjectStore('kv');
      d.createObjectStore('frames', { keyPath: 'fid' });
      d.createObjectStore('crops', { keyPath: 'key' });
    };
    r.onsuccess = () => ok(r.result);
    r.onerror = () => no(r.error);
    r.onblocked = () => no(new Error('IndexedDB is blocked by another tab'));
  });
  return dbp;
}

async function tx(stores, mode, fn) {
  const d = await open();
  const t = d.transaction(stores, mode);
  const done = new Promise((ok, no) => { t.oncomplete = () => ok(); t.onerror = () => no(t.error); t.onabort = () => no(t.error); });
  const out = await fn(...(Array.isArray(stores) ? stores : [stores]).map(s => t.objectStore(s)));
  await done;
  return out;
}

export const get = key => tx('kv', 'readonly', s => req(s.get(key)));
export const set = (key, value) => tx('kv', 'readwrite', s => { s.put(value, key); });

export const fid = (book, path, size, mtime) => `${book}\n${path}\n${size}\n${mtime}`;
export const cropKey = (f, sn) => `${f}\n${sn}`;

export const frame = id => tx('frames', 'readonly', s => req(s.get(id)));
export const allFrames = () => tx('frames', 'readonly', s => req(s.getAll()));
export const crop = key => tx('crops', 'readonly', s => req(s.get(key)));

// a frame's row and its crops in one transaction: a frame is either fully stored or not at all
export function putFrame(rec, crops) {
  return tx(['frames', 'crops'], 'readwrite', (f, c) => {
    f.put(rec);
    for (const [sn, v] of Object.entries(crops || {})) if (v) c.put({ key: cropKey(rec.fid, sn), blob: v.blob, box: v.box });
  });
}

export function clearAll() {
  return tx(['kv', 'frames', 'crops'], 'readwrite', (k, f, c) => { k.clear(); f.clear(); c.clear(); });
}
