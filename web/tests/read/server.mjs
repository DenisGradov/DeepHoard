// Static server for the browser parity tests (127.0.0.1 only), with the cross-origin isolation headers the WASM
// threads need. Routes:
//   /app/*      web/app                 /tests/*   web/tests/read          /ort/*  onnxruntime-web dist
//   /models/*   DEEPHOARD_WEB_MODELS (the ONNX files, crnn_chars.json)
//   /e10/*      models/e10 of the repository (tokenizer.json, processor_config.json)
//   /data/*     data/ of the repository (weights_v3.json)
//   /fx/*       the fixtures folder (read/)
//   POST /result/<name>  -> <fixtures>/out/<name>.json
//   node web/tests/read/server.mjs [port]
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { WEB, REPO, FX, HERE, modelsDir } from './common.mjs';

const PORT = +(process.argv[2] || 8797);
const ROUTES = {
  '/app/': path.join(WEB, 'app'),
  '/tests/': HERE,
  '/ort/': path.join(WEB, 'node_modules', 'onnxruntime-web', 'dist'),
  '/models/': modelsDir(),
  '/e10/': path.join(REPO, 'models', 'e10'),
  '/data/': path.join(REPO, 'data'),
  '/fx/': FX,
};
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm',
  '.json': 'application/json' };
const OUT = path.join(FX, 'out');
fs.mkdirSync(OUT, { recursive: true });

http.createServer((req, res) => {
  const hdr = { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp', 'Cache-Control': 'no-store' };
  const url = decodeURIComponent(req.url.split('?')[0]);
  if (req.method === 'POST' && url.startsWith('/result/')) {
    const name = url.slice(8).replace(/[^\w.-]/g, '_');
    const out = fs.createWriteStream(path.join(OUT, `${name}.json`));
    req.pipe(out);
    req.on('end', () => { res.writeHead(200, hdr); res.end('ok'); });
    return;
  }
  const pre = Object.keys(ROUTES).find(p => url.startsWith(p));
  if (!pre) { res.writeHead(404, hdr); res.end(); return; }
  const root = ROUTES[pre], file = path.resolve(root, url.slice(pre.length));
  if (!file.startsWith(path.resolve(root)) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) { res.writeHead(404, hdr); res.end(); return; }
  hdr['Content-Type'] = TYPES[path.extname(file)] || 'application/octet-stream';
  hdr['Content-Length'] = fs.statSync(file).size;
  res.writeHead(200, hdr);
  fs.createReadStream(file).pipe(res);
}).listen(PORT, '127.0.0.1', () => console.log(`serving on http://127.0.0.1:${PORT}/ pid ${process.pid}`));
