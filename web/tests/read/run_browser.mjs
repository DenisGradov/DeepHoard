// Drives the installed Chrome (playwright-core, headless, WebGPU on) through e2e.html for each model set; starts and
// stops its own static server. Results: <fixtures>/out/e2e_<set>.json; then run compare_e2e.mjs.
//   node web/tests/read/run_browser.mjs [exact] [compact] [--limit N] [--threads 8] [--headed]
import { spawn, execFile } from 'node:child_process';
import path from 'node:path';
import { chromium } from 'playwright-core';
import { HERE } from './common.mjs';

const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const sets = args.filter((a, i) => !a.startsWith('--') && !(i > 0 && args[i - 1].startsWith('--') && args[i - 1] !== '--headed'));
const CHROME = process.env.CHROME || 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const PORT = 8797;
const gpuMem = () => new Promise(r => execFile('nvidia-smi', ['--query-gpu=memory.used', '--format=csv,noheader,nounits'],
  (e, out) => r(e ? null : +out.trim().split('\n')[0])));

const server = spawn(process.execPath, [path.join(HERE, 'server.mjs'), String(PORT)], { stdio: ['ignore', 'pipe', 'inherit'] });
await new Promise(r => server.stdout.once('data', r));
console.log('server pid', server.pid);
try {
  for (const set of (sets.length ? sets : ['exact', 'compact'])) {
    const before = await gpuMem();
    let peak = before, polling = true;
    const poll = (async () => { while (polling) { const m = await gpuMem(); if (m > peak) peak = m; await new Promise(r => setTimeout(r, 300)); } })();
    const browser = await chromium.launch({ executablePath: CHROME, headless: !args.includes('--headed'),
      args: ['--enable-unsafe-webgpu', '--enable-features=WebGPUDeveloperFeatures', '--force_high_performance_gpu'] });
    const page = await browser.newPage();
    page.on('console', m => { if (m.text().startsWith('[e2e]')) console.log(set, m.text().slice(6)); });
    page.on('pageerror', e => console.log(set, 'pageerror', e.message));
    const t0 = Date.now();
    const qs = new URLSearchParams({ set, threads: opt('--threads', '8'), limit: opt('--limit', '0') });
    await page.goto(`http://127.0.0.1:${PORT}/tests/e2e.html?${qs}`);
    await page.waitForFunction(() => document.title === 'DONE', null, { timeout: 60 * 60 * 1000, polling: 1000 });
    await browser.close();
    polling = false; await poll;
    console.log(JSON.stringify({ set, wall_s: (Date.now() - t0) / 1000, gpu_mib_before: before, gpu_mib_peak: peak }));
  }
} finally {
  server.kill();
}
