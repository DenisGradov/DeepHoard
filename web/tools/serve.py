#!/usr/bin/env python3
"""Local preview of the built site with the headers the web version needs. Standard library only.

    python web/build.py
    python web/tools/serve.py --models C:/path/to/deephoard_web_models     # http://127.0.0.1:8794/

Serves web/dist; /models/... is served from the folder given by --models (it holds v1/manifest.json and the model
files; they never go into the repository). Like the production nginx, every answer carries
Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: require-corp (cross-origin isolation:
WASM threads), and /models/ answers HTTP Range requests (a broken download goes on where it stopped).
127.0.0.1 only.
"""
from __future__ import annotations

import argparse
import email.utils
import os
import re
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

DIST = Path(__file__).resolve().parent.parent / "dist"
TYPES = {
    ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".mjs": "text/javascript; charset=utf-8",
    ".wasm": "application/wasm", ".json": "application/json", ".onnx": "application/octet-stream",
    ".css": "text/css; charset=utf-8", ".webp": "image/webp", ".png": "image/png", ".ico": "image/x-icon",
    ".svg": "image/svg+xml", ".txt": "text/plain; charset=utf-8", ".md": "text/markdown; charset=utf-8",
    ".xml": "application/xml", ".webmanifest": "application/manifest+json",
}
CHUNK = 4 << 20


class Handler(SimpleHTTPRequestHandler):
    models: Path | None = None
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        if os.environ.get("SERVE_QUIET") != "1":
            super().log_message(fmt, *args)

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def resolve(self) -> Path | None:
        url = unquote(urlsplit(self.path).path)
        if url.startswith("/models/") and self.models:
            root, rel = self.models, url[len("/models/"):]
        else:
            root, rel = DIST, url.lstrip("/")
        p = (root / rel).resolve()
        if root.resolve() not in p.parents and p != root.resolve():
            return None
        if p.is_dir():
            p = p / "index.html"
        return p if p.is_file() else None

    def do_HEAD(self):
        self.serve(head=True)

    def do_GET(self):
        self.serve(head=False)

    def serve(self, head: bool):
        p = self.resolve()
        if not p:
            nf = DIST / "404.html"
            body = nf.read_bytes() if nf.exists() else b"not found"
            self.send_response(404)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if not head:
                self.wfile.write(body)
            return
        size = p.stat().st_size
        start, end, status = 0, size - 1, 200
        rng = self.headers.get("Range")
        if rng:
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip())
            if m and (m.group(1) or m.group(2)):
                if m.group(1):
                    start = int(m.group(1))
                    end = int(m.group(2)) if m.group(2) else size - 1
                else:
                    start = max(0, size - int(m.group(2)))
                end = min(end, size - 1)
                if start > end or start >= size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                status = 206
        self.send_response(status)
        self.send_header("Content-Type", TYPES.get(p.suffix.lower(), "application/octet-stream"))
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Last-Modified", email.utils.formatdate(p.stat().st_mtime, usegmt=True))
        is_model = unquote(urlsplit(self.path).path).startswith("/models/")
        self.send_header("Cache-Control", "no-cache" if (p.suffix in (".html", ".txt", ".xml", ".md") or is_model and p.name == "manifest.json") else "public, max-age=3600")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if head:
            return
        with p.open("rb") as f:
            f.seek(start)
            left = end - start + 1
            try:
                while left > 0:
                    b = f.read(min(CHUNK, left))
                    if not b:
                        break
                    self.wfile.write(b)
                    left -= len(b)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", help="folder served at /models/ (it holds <version>/manifest.json)")
    ap.add_argument("--port", type=int, default=8794)
    a = ap.parse_args()
    if not DIST.exists():
        sys.exit("web/dist is missing: run python web/build.py first")
    Handler.models = Path(a.models).resolve() if a.models else None
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"serving {DIST} on http://127.0.0.1:{a.port}/ (models: {Handler.models or 'none'}) pid {os.getpid()}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
