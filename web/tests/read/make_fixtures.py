"""Reference data for the parity tests of web/app/read (the v3 search in the browser), made with the real program.

Run with the program's own environment (.venv-htr); it only reads the repository and the job folders and writes into
the fixtures folder, which must be outside the repository (scans and anything made from them never go in).

    set DEEPHOARD_WEB_FIXTURES=C:\\...\\deephoard_web_fixtures
    python web/tests/read/make_fixtures.py panels  --jobs <job dir> [<job dir> ...]
    python web/tests/read/make_fixtures.py texts                      # greedy CTC text of every line (to pick surnames)
    python web/tests/read/make_fixtures.py run     --queries q.txt    # python -m deephoard.search --no-bind --no-profile
    python web/tests/read/make_fixtures.py stages  --queries q.txt    # intermediate values of every frame, bf16 and fp32
    python web/tests/read/make_fixtures.py forms   --queries q.txt    # surname forms
    python web/tests/read/make_fixtures.py tokenizer                  # token ids and offsets of the stage texts + extra texts

Layout of <fixtures>/read/: frames.json, panels/<job>/<panel>.gray (raw 8-bit), queries.json, ref/...
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def fixtures_dir() -> Path:
    v = os.environ.get("DEEPHOARD_WEB_FIXTURES")
    if not v:
        sys.exit("set DEEPHOARD_WEB_FIXTURES to the fixtures folder (outside the repository)")
    p = Path(v)
    p = p if p.name == "read" else p / "read"
    if REPO.resolve() in p.resolve().parents:
        sys.exit("the fixtures folder must be outside the repository")
    p.mkdir(parents=True, exist_ok=True)
    return p


FX = fixtures_dir()
REF = FX / "ref"
REF.mkdir(exist_ok=True)
STAGES = REF / "stages"
STAGES.mkdir(exist_ok=True)


def load_frames():
    return json.loads((FX / "frames.json").read_text(encoding="utf-8"))


def read_queries(path):
    qs = [x.strip() for x in Path(path).read_text(encoding="utf-8-sig").splitlines() if x.strip() and not x.startswith("#")]
    (FX / "queries.json").write_text(json.dumps(qs, ensure_ascii=False), encoding="utf-8")
    return qs


def cmd_panels(a):
    from PIL import Image

    from deephoard.search import frames_from_boxes
    out = []
    jobs = {}
    for jd in a.jobs:
        jd = Path(jd)
        job = jd.name
        boxes = next((jd / "rfdetr_boxes").glob("*.jsonl"))
        pages = jd / "panels" / boxes.stem
        jobs[job] = {"pages": str(pages), "boxes": str(boxes)}
        pdir = FX / "panels" / job
        pdir.mkdir(parents=True, exist_ok=True)
        for fr, panels in frames_from_boxes(boxes).items():
            ps = []
            for image, bbs in panels:
                im = Image.open(pages / image).convert("L")
                f = pdir / (Path(image).stem + ".gray")
                if not f.exists():
                    f.write_bytes(im.tobytes())
                ps.append({"name": image, "file": f"panels/{job}/{f.name}", "width": im.width, "height": im.height, "lines": bbs})
            out.append({"id": f"{job}/{fr}", "job": job, "frame": fr, "panels": ps})
    (FX / "frames.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    (FX / "jobs.json").write_text(json.dumps(jobs, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(out), "frames,", sum(len(p["lines"]) for f in out for p in f["panels"]), "boxes")


def panel_images(fr):
    from PIL import Image
    return {p["name"]: Image.frombytes("L", (p["width"], p["height"]), (FX / p["file"]).read_bytes()) for p in fr["panels"]}


def prepare_mem(fr):
    """search.prepare on the panels of the fixtures (same code, images from memory)."""
    from PIL import Image
    pages = panel_images(fr)
    arrs, meta, u8 = [], [], []
    for p in fr["panels"]:
        page = pages[p["name"]]
        for bb in p["lines"]:
            x0, y0, x1, y1 = bb
            if x1 - x0 < 60 or y1 - y0 < 4:
                continue
            im = page.crop((max(0, x0 - 8), max(0, y0 - 8), x1 + 8, y1 + 8))
            w_crop = im.width
            im = im.resize((max(16, int(128 * im.width / im.height)), 128), Image.LANCZOS)
            u8.append(np.asarray(im, dtype=np.uint8))
            arrs.append((np.asarray(im, dtype=np.float32) / 255.0 - 0.5) / 0.5)
            meta.append({"image": p["name"], "bbox": bb, "sx": w_crop / im.width})
    return pages, arrs, meta, u8


def cmd_texts(a):
    import torch

    from deephoard import v3core as V
    from deephoard.crnn_model import CRNN
    ck = torch.load(REPO / "models/crnn_ctc_russian/best_model.pt", map_location="cpu", weights_only=False)
    i2c = {int(k): v for k, v in ck["idx2char"].items()}
    m = CRNN(num_classes=ck["model_state_dict"]["fc.weight"].shape[0])
    m.load_state_dict(ck["model_state_dict"])
    m = m.cuda().eval()
    for fr in load_frames():
        _, arrs, meta, _ = prepare_mem(fr)
        W = max(x.shape[1] for x in arrs)
        x = np.zeros((len(arrs), 1, 128, W), np.float32)
        for j, r in enumerate(arrs):
            x[j, 0, :, :r.shape[1]] = r
        outs = V.crnn_exact(m, torch.from_numpy(x).cuda(), [r.shape[1] for r in arrs])
        for o in outs:
            prev, s = -1, []
            for i in o.argmax(-1).tolist():
                if i and i != prev:
                    s.append(i2c.get(i, ""))
                prev = i
            print(fr["id"], "".join(s))


def cmd_run(a):
    """The real program, once per job (v3 path), into a scratch output folder."""
    qs = read_queries(a.queries)
    jobs = json.loads((FX / "jobs.json").read_text(encoding="utf-8"))
    out = FX / "scratch_out"
    rows = []
    for job, j in jobs.items():
        qf = FX / "queries.txt"
        qf.write_text("\n".join(qs) + "\n", encoding="utf-8")
        # profiles too: the program writes <query>.suggested.json into DEEPHOARD_PROFILES (default: the repository)
        env = dict(os.environ, DEEPHOARD_OUT=str(out), DEEPHOARD_PROFILES=str(out / "profiles"), PYTHONIOENCODING="utf-8")
        t0 = time.time()
        subprocess.run([sys.executable, "-X", "utf8", "-m", "deephoard.search", "--pages", j["pages"], "--boxes", j["boxes"],
                        "--key", job, "--name", job, "--queries", str(qf), "--no-bind", "--no-profile", "--out", str(out)],
                       cwd=str(REPO), env=env, check=True)
        print(job, "done in", round(time.time() - t0, 1), "s")
        for l in (out / "runs" / f"{job}.jsonl").open(encoding="utf-8"):
            r = json.loads(l)
            r["job"] = job
            rows.append(r)
    with (REF / "rows_program.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(rows), "rows")


def cmd_forms(a):
    from deephoard import v3core as V
    from deephoard.forms import new_forms, new_forms_lite
    from deephoard.textnorm import forms as old_forms
    from deephoard.textnorm import nrm
    qs = read_queries(a.queries)
    extra = ["Иванов", "Петров", "Шевченко", "Ковальчук", "Сидорова", "Бойко", "Мельник", "Ткаченко", "Кравец",
             "Олійник", "Соловьёвъ", "Ѳедоровъ", "Бѣлый", "Кузьмичъ", "Заяць", "Гай", "Грицай", "Добрянская",
             "Остапчикова", "Хижнячка", "Малышова", "Пензиева", "Медведенкова", "Яковлевъ", "Чуб", "Ли", "Ус",
             "Борисенко", "Шевчук", "Коваль", "Литвинъ", "Мороз", "Лысенко", "Руденко", "Савчук", "Гончаренко",
             "Ивановна", "Ильинъ", "Сѣровъ", "Ѳомина", "Яценко-Петрова", "Д'Аламбер", "Кий", "Олексій", "Юрьев"]
    out = {}
    for q in qs + extra:
        sn = nrm(q)
        out[q] = {"sn": sn, "forms_v3": V.forms_for(sn), "textnorm": sorted(old_forms(sn)) if sn else [],
                  "new_forms": new_forms(sn) if len(sn) else [], "new_forms_lite": new_forms_lite(sn) if len(sn) else [],
                  "forms_lite": V.forms_for(sn, (), True), "forms_full": V.forms_for(sn, (), "full"),
                  "with_variants": V.forms_for(sn, ["Петровъ", "Іванъ"])}
    (REF / "forms.json").write_text(json.dumps(out, ensure_ascii=False, indent=0), encoding="utf-8")
    print(len(out), "surnames")


def cmd_stages(a):
    """One FastSearch (bf16, as the program runs), every frame through run_frame with its pieces recorded; then the
    same e10 inputs scored by an fp32 copy of e10 (no autocast, no TF32)."""
    import torch

    from deephoard import search as S
    from deephoard import v3core as V
    from deephoard.engine import crop as e10_crop
    from deephoard.textnorm import nrm
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    qs = read_queries(a.queries)
    sns = sorted(set(nrm(q) for q in qs))
    fs = S.FastSearch(bind=False, profiles={})
    rec = {}
    orig = {"crnn_pass": fs.crnn_pass, "keyword_pass": fs.keyword_pass, "encode": fs.eng.encode, "score": fs.eng.score,
            "split_best": V.split_best, "stitched": V.stitched}

    def crnn_pass(arrs):
        Z, lens = orig["crnn_pass"](arrs)
        rec["Z"] = Z.float().cpu().numpy()
        rec["lens"] = list(lens)
        return Z, lens

    def keyword_pass(Z, s):
        r = orig["keyword_pass"](Z, s)
        rec["spans"] = {k: list(v) for k, v in r.items()}
        return r

    def split_best(lps, pairs, sn_forms, *args):
        r = orig["split_best"](lps, pairs, sn_forms, *args)
        rec["pairs"] = [list(p) for p in pairs]
        rec["splits"] = {k: list(v) for k, v in r.items()}
        return r

    def stitched(*args):
        im = orig["stitched"](*args)
        rec.setdefault("stitch_args", []).append([args[2], args[3], args[4]])
        return im

    def encode(ims):
        rec["ims"] = ims
        return orig["encode"](ims)

    def score(enc, items):
        r = orig["score"](enc, items)
        rec["items"] = [list(it) for it in items]
        rec["llr_bf16"] = list(r)
        return r
    fs.crnn_pass, fs.keyword_pass, fs.eng.encode, fs.eng.score = crnn_pass, keyword_pass, encode, score
    V.split_best, V.stitched = split_best, stitched
    frames = load_frames()
    zkeep = {f["id"] for f in frames} if a.keep_z == "all" else set(a.keep_z.split(",")) if a.keep_z else {f["id"] for f in frames[:4]}
    proc = fs.eng.proc
    rows = []
    saved = []
    for fr in frames:
        rec.clear()
        pages, arrs, meta, u8 = prepare_mem(fr)
        res = fs.run_frame(pages, arrs, meta, sns)
        for r_ in res.values():
            r_.pop("_li", None)
        rows.append({"job": fr["job"], "frame": fr["frame"], "n_lines": len(arrs), "q": res})
        fid = fr["id"].replace("/", "__")
        # CRNN input (8-bit, after the LANCZOS resize) of every line
        with (STAGES / f"{fid}.crnn_u8.bin").open("wb") as fh:
            for x in u8:
                fh.write(x.tobytes())
        # e10 images: the crop / stitched image (grayscale, before the processor) and the processor's resized 8-bit image
        ims = rec.get("ims", [])
        with (STAGES / f"{fid}.e10_in.bin").open("wb") as fh:
            for im in ims:
                fh.write(np.asarray(im.convert("L"), np.uint8).tobytes())
        res_u8 = []
        for im in ims:
            t = torch.from_numpy(np.asarray(im)).permute(2, 0, 1).contiguous()[None]
            o = proc.image_processor.resize(t, size=proc.image_processor.size, resample=proc.image_processor.resample)
            res_u8.append(o[0, 0].numpy())
            assert torch.equal(o[0, 0], o[0, 1]) and torch.equal(o[0, 0], o[0, 2])
        with (STAGES / f"{fid}.e10_u8.bin").open("wb") as fh:
            for x in res_u8:
                fh.write(np.ascontiguousarray(x, np.uint8).tobytes())
        if ims and fr["id"] == frames[0]["id"]:
            px = proc(images=ims[:1], return_tensors="pt").pixel_values.numpy().astype(np.float32)
            px.tofile(STAGES / f"{fid}.e10_px0.f32")
        if fr["id"] in zkeep:
            Z = rec["Z"]
            Z.astype(np.float32).tofile(STAGES / f"{fid}.Z.f32")
        ids = rec["Z"].argmax(-1).tolist()
        st = {"id": fr["id"], "sns": sns, "lens": rec["lens"], "Z_shape": list(rec["Z"].shape), "Z_saved": fr["id"] in zkeep,
              "meta": meta, "crnn_widths": [int(x.shape[1]) for x in u8],
              "greedy": [fs.greedy(ids[i][:rec["lens"][i]]) for i in range(len(rec["lens"]))],
              "argmax": [ids[i][:rec["lens"][i]] for i in range(len(rec["lens"]))],
              "spans": rec.get("spans", {}), "pairs": rec.get("pairs", []), "splits": rec.get("splits", {}),
              "items": rec.get("items", []), "llr_bf16": rec.get("llr_bf16", []), "stitch_args": rec.get("stitch_args", []),
              "e10_sizes": [[im.width, im.height] for im in ims]}
        saved.append((fid, st, ims, rec.get("items", [])))
        print(fr["id"], len(arrs), "lines", len(ims), "e10 images", flush=True)
    del fs
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    # fp32 reference of e10 on the same images and items
    from transformers import VisionEncoderDecoderModel
    from transformers.modeling_outputs import BaseModelOutput
    model = VisionEncoderDecoderModel.from_pretrained(str(REPO / "models/e10"), torch_dtype=torch.float32).cuda().eval()
    tok = proc.tokenizer
    for fid, st, ims, items in saved:
        llr32, toks = [], []
        if items:
            with torch.no_grad():
                px = proc(images=ims, return_tensors="pt").pixel_values.cuda()
                enc = torch.cat([model.encoder(pixel_values=px[i:i + 8]).last_hidden_state for i in range(0, len(px), 8)])
                texts = [it[1] for it in items]
                et = tok(texts, padding=True, truncation=True, max_length=96, return_tensors="pt", return_offsets_mapping=True)
                offs = et.pop("offset_mapping")
                labels = et.input_ids.masked_fill(et.attention_mask == 0, -100)
                dec_in = torch.full_like(labels, 0)
                dec_in[:, 1:] = labels[:, :-1].masked_fill(labels[:, :-1] == -100, 0)
                dec_in[:, 0] = model.config.decoder_start_token_id
                sel = torch.zeros(labels.shape, dtype=torch.bool)
                for r, (_li, _p, c0, c1) in enumerate(items):
                    o = offs[r]
                    sel[r] = (o[:, 1] > o[:, 0]) & ~((o[:, 1] <= c0) | (o[:, 0] >= c1))
                hs = enc.index_select(0, torch.tensor([it[0] for it in items], device="cuda"))
                lg = model(encoder_outputs=BaseModelOutput(last_hidden_state=hs), decoder_input_ids=dec_in.cuda()).logits.float()
                lab = labels.clamp(min=0).cuda()
                tl = lg.gather(-1, lab.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(lg, -1)
                llr32 = (tl * sel.cuda()).sum(-1).cpu().tolist()
                for r in range(len(items)):
                    toks.append({"ids": [int(v) for v, m in zip(et.input_ids[r], et.attention_mask[r]) if m],
                                 "offsets": [[int(x), int(y)] for (x, y), m in zip(offs[r].tolist(), et.attention_mask[r]) if m],
                                 "sel": [bool(v) for v, m in zip(sel[r], et.attention_mask[r]) if m],
                                 "token_logp_fp32": [float(v) for v, m in zip(tl[r].cpu(), et.attention_mask[r]) if m]})
        st["llr_fp32"] = llr32
        st["tokens"] = toks
        (STAGES / f"{fid}.json").write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
    with (REF / "rows_dump.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(rows), "rows")


def cmd_tokenizer(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(REPO / "models/e10"))
    texts = []
    for f in sorted(STAGES.glob("*.json")):
        st = json.loads(f.read_text(encoding="utf-8"))
        texts += [it[1] for it in st.get("items", [])]
        texts += st.get("greedy", [])
    texts += ["Иванъ Петровъ, сынъ Ѳеодора", "  двойной  пробѣлъ ", "Шевченко-|ко", "Іоаннъ «Ѵ» №5 1840 г.", "а", "",
              "Ковальчукъ; Мельникова: (Бойко) ...", "мѣщанинъ Ѳ. Ѣ. ї і ѳ ѵ ё Ё Ї", "кр-нъ  с. Ново\u2014Михайловка \u2013 3",
              "abc DEF Ivan's", "\t таб\nстрока", "½ ¹ ² ⁴ ‘ ’ “ ” „ … ~", "ʼ ˊ ̬ γ ӓ ӱ ң һ"]
    out = []
    for t in texts:
        e = tok(t, return_offsets_mapping=True)
        out.append({"text": t, "ids": e.input_ids, "offsets": [list(o) for o in e.offset_mapping]})
    long = " ".join(["Петровъ"] * 70)
    e = tok([long, "Иванъ"], padding=True, truncation=True, max_length=96, return_offsets_mapping=True)
    batch = {"texts": [long, "Иванъ"], "ids": e.input_ids, "attention_mask": e.attention_mask, "offsets": [[list(o) for o in r] for r in e.offset_mapping]}
    (REF / "tokenizer.json").write_text(json.dumps({"single": out, "batch": batch}, ensure_ascii=False), encoding="utf-8")
    print(len(out), "texts")


def cmd_topk(a):
    """torch.topk(2) on CPU tensors with many ties (the line choice of search.keyword_pass)."""
    import random

    import torch
    random.seed(7)
    cases = []
    for _ in range(6000):
        n = random.choice([random.randint(1, 40), random.randint(30, 140), random.randint(120, 300)])
        vals = sorted({random.choice([0.0, -0.5, -1.25, -3.0, -7.5, -60.0, -1e4]) for _ in range(4)})
        v = [random.choice(vals) for _ in range(n)]
        t = torch.tensor(v, dtype=torch.float32)
        k = min(2, n)
        val, idx = t.topk(k)
        cases.append({"v": v, "idx": idx.tolist(), "val": val.tolist()})
    (REF / "topk.json").write_text(json.dumps(cases), encoding="utf-8")
    print(len(cases), "cases")


def cmd_resample(a):
    """Random-noise images through Pillow (LANCZOS, BICUBIC, any sizes) and the e10 processor's torch resize."""
    import random

    import torch
    from PIL import Image
    from torchvision.transforms.v2 import functional as tvF
    random.seed(3)
    rng = np.random.default_rng(3)
    cases = []
    blob = bytearray()
    for t in range(300):
        w, h = random.randint(1, 400), random.randint(1, 400)
        ow, oh = random.randint(1, 300), random.randint(1, 300)
        kind = random.choice(["lanczos", "bicubic", "torch"])
        if kind == "torch":
            ow, oh = random.choice([(1022, 182), (ow, oh)])
        x = rng.integers(0, 256, (h, w), dtype=np.uint8)
        if kind == "torch":
            o = tvF.resize(torch.from_numpy(x)[None, None].expand(1, 3, h, w).contiguous(), [oh, ow],
                           interpolation=tvF.InterpolationMode.BICUBIC, antialias=True)[0, 0].numpy()
        else:
            o = np.asarray(Image.fromarray(x).resize((ow, oh), Image.LANCZOS if kind == "lanczos" else Image.BICUBIC))
        cases.append({"kind": kind, "w": w, "h": h, "ow": ow, "oh": oh, "in": len(blob)})
        blob += x.tobytes()
        cases[-1]["out"] = len(blob)
        blob += np.ascontiguousarray(o, np.uint8).tobytes()
    (REF / "resample.bin").write_bytes(bytes(blob))
    (REF / "resample.json").write_text(json.dumps(cases), encoding="utf-8")
    print(len(cases), "cases")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["panels", "texts", "run", "stages", "forms", "tokenizer", "topk", "resample"])
    ap.add_argument("--jobs", nargs="*", default=[])
    ap.add_argument("--queries", default=str(FX / "queries.txt"))
    ap.add_argument("--keep-z", default="", help="frame ids (job/frame) whose CTC posteriors are saved (default: first 4)")
    a = ap.parse_args()
    {"panels": cmd_panels, "texts": cmd_texts, "run": cmd_run, "stages": cmd_stages, "forms": cmd_forms,
     "tokenizer": cmd_tokenizer, "topk": cmd_topk, "resample": cmd_resample}[a.mode](a)


if __name__ == "__main__":
    main()
