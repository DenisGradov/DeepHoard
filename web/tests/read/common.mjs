// Shared helpers of the parity tests: where the fixtures are, reading them, small statistics.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const HERE = path.dirname(fileURLToPath(import.meta.url));
export const WEB = path.resolve(HERE, '..', '..');
export const REPO = path.resolve(WEB, '..');

export function fixturesDir() {
  const v = process.env.DEEPHOARD_WEB_FIXTURES;
  if (!v) { console.error('set DEEPHOARD_WEB_FIXTURES to the fixtures folder (outside the repository; it holds read/ made by make_fixtures.py)'); process.exit(2); }
  return path.basename(v) === 'read' ? v : path.join(v, 'read');
}
export const FX = fixturesDir();
export const REF = path.join(FX, 'ref');
export const STAGES = path.join(REF, 'stages');

export const readJson = p => JSON.parse(fs.readFileSync(p, 'utf8'));
export const readJsonl = p => fs.readFileSync(p, 'utf8').split('\n').filter(l => l.trim()).map(l => JSON.parse(l));
export function readF32(p) { const b = fs.readFileSync(p); return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4); }
export function readU8(p) { const b = fs.readFileSync(p); return new Uint8Array(b.buffer, b.byteOffset, b.byteLength); }

export function stats(xs) {
  if (!xs.length) return { n: 0 };
  const a = xs.map(Math.abs);
  return { n: xs.length, max: Math.max(...a), mean: a.reduce((s, x) => s + x, 0) / a.length };
}
export const fmt = (x, d = 4) => (x === undefined || x === null) ? '-' : (Math.abs(x) < 1e-3 && x !== 0 ? x.toExponential(2) : x.toFixed(d));

// The CTC reader's character table (idx2char of the checkpoint), saved next to the models by export_assets.py.
export function modelsDir() {
  return process.env.DEEPHOARD_WEB_MODELS || path.resolve(REPO, '..', '_working', 'deephoard_web_spike', 'onnx');
}

let failures = 0;
export function check(ok, msg) { console.log(`${ok ? 'ok  ' : 'FAIL'} ${msg}`); if (!ok) failures++; }
export function done() { if (failures) { console.log(`${failures} check(s) failed`); process.exitCode = 1; } }
