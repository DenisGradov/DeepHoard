// Model files in the visitor's browser: downloaded once, verified by sha256 while they stream in, kept for the next
// visit. Runs in a Web Worker (the OPFS sync access handle exists only there).
//
//   const st = await openStore(version, baseUrl)   // baseUrl: where the manifest lives, e.g. '/models/v1/'
//   st.kind                                         // 'opfs' (Origin Private File System) or 'cache' (Cache API)
//   await st.has(name, info)                        // info = manifest.files[name]: stored and verified?
//   await st.download(name, info, { onBytes, signal })
//   await st.read(name) -> Uint8Array;  await st.blobUrl(name) -> blob: URL (revoke it after use)
//   await st.removeAll()                            // every stored version
//
// OPFS layout: /deephoard-models/<version>/<name> and, once the hash matched, <name>.sha256 next to it. A file
// without its .sha256 is a part: the next download goes on from its end (HTTP Range) after hashing what is there.
// The Cache API keeps only whole, verified files (a part cannot be continued there).

import { Sha256 } from './sha256.js';

const ROOT = 'deephoard-models';
const CACHE_PREFIX = 'deephoard-models-';
const RESUME_CHUNK = 8 << 20;

export class StoreError extends Error {
  constructor(code, message) { super(message || code); this.code = code; }
}

const isQuota = e => e && (e.name === 'QuotaExceededError' || /quota/i.test(String(e.message || '')));

async function opfsDir(version, create) {
  const root = await navigator.storage.getDirectory();
  const top = await root.getDirectoryHandle(ROOT, { create });
  return top.getDirectoryHandle(version, { create });
}

async function opfsUsable() {
  try {
    if (!navigator.storage || !navigator.storage.getDirectory) return false;
    const FH = globalThis.FileSystemFileHandle;
    if (!FH || !(FH.prototype.createSyncAccessHandle || FH.prototype.createWritable)) return false;
    await navigator.storage.getDirectory();
    return true;
  } catch { return false; }
}

async function readText(dir, name) {
  try { return await (await (await dir.getFileHandle(name)).getFile()).text(); } catch { return null; }
}

// a writer over an OPFS file that can write at an offset and read back what is there
async function opfsWriter(fh) {
  if (fh.createSyncAccessHandle) {
    const ah = await fh.createSyncAccessHandle();
    return {
      size: () => ah.getSize(),
      truncate: n => ah.truncate(n),
      read: (buf, at) => ah.read(buf, { at }),
      write: (u8, at) => { const n = ah.write(u8, { at }); if (n !== u8.length) throw new StoreError('quota'); },
      close: () => { try { ah.flush(); } finally { ah.close(); } },
    };
  }
  // main-thread style API (no sync handle): slower, still resumable
  const file = await fh.getFile();
  const w = await fh.createWritable({ keepExistingData: true });
  return {
    size: () => file.size,
    truncate: async n => { await w.truncate(n); },
    read: null,
    readFile: () => file,
    write: async (u8, at) => { await w.write({ type: 'write', position: at, data: u8 }); },
    close: () => w.close(),
  };
}

export async function openStore(version, baseUrl) {
  const kind = (await opfsUsable()) ? 'opfs' : (globalThis.caches ? 'cache' : null);
  if (!kind) throw new StoreError('nostore', 'this browser cannot keep files (no OPFS, no Cache API)');
  const url = name => new URL(name, new URL(baseUrl, location.href)).href;

  async function has(name, info) {
    if (kind === 'opfs') {
      try {
        const dir = await opfsDir(version, false);
        if ((await readText(dir, name + '.sha256'))?.trim() !== info.sha256) return false;
        return (await (await dir.getFileHandle(name)).getFile()).size === info.bytes;
      } catch { return false; }
    }
    const c = await caches.open(CACHE_PREFIX + version);
    const m = await c.match(url(name) + '.sha256');
    return !!m && (await m.text()) === info.sha256 && !!(await c.match(url(name)));
  }

  // bytes of a part already on disk (OPFS only), to show how much is left
  async function partBytes(name) {
    if (kind !== 'opfs') return 0;
    try { return (await (await (await opfsDir(version, false)).getFileHandle(name)).getFile()).size; } catch { return 0; }
  }

  async function fetchFrom(name, from, signal) {
    const headers = from ? { Range: `bytes=${from}-` } : {};
    // no-store: the HTTP cache would otherwise keep a second copy of every model file
    const res = await fetch(url(name), { cache: 'no-store', headers, signal });
    if (!res.ok) throw new StoreError('http', `${name}: HTTP ${res.status}`);
    return res;
  }

  async function downloadOpfs(name, info, onBytes, signal) {
    const dir = await opfsDir(version, true);
    try { await dir.removeEntry(name + '.sha256'); } catch { /* not there */ }
    const fh = await dir.getFileHandle(name, { create: true });
    const wr = await opfsWriter(fh);
    let h = new Sha256();
    try {
      let at = await wr.size();
      if (at > info.bytes) { await wr.truncate(0); at = 0; }
      if (at > 0) {
        // what is already there must enter the hash before the rest does
        if (wr.read) {
          const buf = new Uint8Array(RESUME_CHUNK);
          for (let p = 0; p < at; p += RESUME_CHUNK) {
            const n = wr.read(buf.subarray(0, Math.min(RESUME_CHUNK, at - p)), p);
            h.update(buf.subarray(0, n));
          }
        } else {
          const rd = wr.readFile().slice(0, at).stream().getReader();
          for (;;) { const { done, value } = await rd.read(); if (done) break; h.update(value); }
        }
        onBytes(at, 'resume');
      }
      // a part that is already whole (stopped between its last byte and its .sha256) is only checked: a Range from
      // its end would get HTTP 416
      if (at < info.bytes) {
        const res = await fetchFrom(name, at, signal);
        if (at > 0 && res.status !== 206) {
          // the server ignored the Range: start this file over
          onBytes(-at, 'restart');
          await wr.truncate(0); at = 0;
          h = new Sha256();
        }
        const rd = res.body.getReader();
        for (;;) {
          const { done, value } = await rd.read();
          if (done) break;
          await wr.write(value, at);
          h.update(value);
          at += value.length;
          onBytes(value.length);
        }
      }
      if (at !== info.bytes) throw new StoreError('size', `${name}: ${at} bytes, expected ${info.bytes}`);
      const got = h.hex();
      if (got !== info.sha256) {
        await wr.truncate(0);
        onBytes(-at, 'restart');
        throw new StoreError('checksum', `${name}: sha256 ${got}, expected ${info.sha256}`);
      }
    } catch (e) {
      if (isQuota(e)) throw new StoreError('quota', String(e.message || e));
      throw e;
    } finally {
      await wr.close();
    }
    const mh = await dir.getFileHandle(name + '.sha256', { create: true });
    const mw = await mh.createWritable?.();
    if (mw) { await mw.write(info.sha256); await mw.close(); }
    else { const ah = await mh.createSyncAccessHandle(); ah.truncate(0); ah.write(new TextEncoder().encode(info.sha256), { at: 0 }); ah.flush(); ah.close(); }
  }

  async function downloadCache(name, info, onBytes, signal) {
    const c = await caches.open(CACHE_PREFIX + version);
    const res = await fetchFrom(name, 0, signal);
    const h = new Sha256();
    let n = 0;
    const counted = res.body.pipeThrough(new TransformStream({
      transform(chunk, ctl) { h.update(chunk); n += chunk.length; onBytes(chunk.length); ctl.enqueue(chunk); },
    }));
    // the hash is known only at the end: the file goes in first, its marker only once the hash matched
    const marker = url(name) + '.sha256';
    try {
      await c.delete(marker);
      await c.put(url(name), new Response(counted, { headers: { 'content-type': 'application/octet-stream' } }));
      const got = h.hex();
      if (n !== info.bytes || got !== info.sha256) {
        await c.delete(url(name));
        onBytes(-n, 'restart');
        throw new StoreError('checksum', `${name}: ${n} bytes, sha256 ${got}`);
      }
      await c.put(marker, new Response(info.sha256));
    } catch (e) {
      if (isQuota(e)) { await c.delete(url(name)); throw new StoreError('quota', String(e.message || e)); }
      throw e;
    }
  }

  return {
    kind,
    has,
    partBytes,
    async download(name, info, { onBytes = () => {}, signal } = {}) {
      return kind === 'opfs' ? downloadOpfs(name, info, onBytes, signal) : downloadCache(name, info, onBytes, signal);
    },
    async read(name) {
      if (kind === 'opfs') {
        const f = await (await (await opfsDir(version, false)).getFileHandle(name)).getFile();
        return new Uint8Array(await f.arrayBuffer());
      }
      const r = await (await caches.open(CACHE_PREFIX + version)).match(url(name));
      if (!r) throw new StoreError('missing', name);
      return new Uint8Array(await r.arrayBuffer());
    },
    // a blob: URL of the stored file (disk-backed, not read into memory): onnxruntime-web fetches it itself, so only
    // the model being opened is in memory at a time
    async blobUrl(name) {
      if (kind === 'opfs') return URL.createObjectURL(await (await (await opfsDir(version, false)).getFileHandle(name)).getFile());
      const r = await (await caches.open(CACHE_PREFIX + version)).match(url(name));
      if (!r) throw new StoreError('missing', name);
      return URL.createObjectURL(await r.blob());
    },
    async removeAll() {
      try { await (await navigator.storage.getDirectory()).removeEntry(ROOT, { recursive: true }); } catch { /* none */ }
      if (globalThis.caches) for (const k of await caches.keys()) if (k.startsWith(CACHE_PREFIX)) await caches.delete(k);
    },
  };
}
