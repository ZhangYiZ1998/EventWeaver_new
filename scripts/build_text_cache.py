#!/usr/bin/env python
"""Precompute two sets of frozen text embeddings **in the file format of the official TMR**,
so that TokenEmbeddings / SentenceEmbeddings in `eventweaver/evaluation/tmr/text.py` read them unchanged.

The two sets (do not mix them up)
--------------------
token_embeddings   distilbert-base-uncased, **one** 768-D vector **per token** -> input of the text tower
sent_embeddings    all-mpnet-base-v2, **one** 768-D vector **per sentence** (mean pooling + L2)
                   -> used only for false-negative filtering in InfoNCE (threshold 0.8) and the retrieval metrics (0.95), not by the model

Tokens are stored in fp32, exactly as the official implementation (no fp16 compression).

Outputs (official layout; a "/" in the model name becomes a subdirectory, as with the upstream os.path.split)
------------------------------------------------------------------------
<out>/token_embeddings/distilbert-base-uncased.npy         (total tokens, 768) float32
<out>/token_embeddings/distilbert-base-uncased_slice.npy   (N, 2) int64  [begin, end) per text
<out>/token_embeddings/distilbert-base-uncased_index.json  {text: row}
<out>/sent_embeddings/sentence-transformers/all-mpnet-base-v2.npy        (N, 768) float32
<out>/sent_embeddings/sentence-transformers/all-mpnet-base-v2_index.json {text: row}

Command-line contract: kebab-case / --out-dir / --dry-run / --json always one object / run_meta.json / exit codes 0, 1, 2, 3.
"""
from __future__ import annotations

import argparse, hashlib, json, os, socket, sys, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from concurrent.futures import ProcessPoolExecutor

EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_MISSING = 0, 1, 2, 3

TOKEN_MODEL = "distilbert-base-uncased"
SENT_MODEL = "sentence-transformers/all-mpnet-base-v2"
TEXT_FIELD = "caption_l1"                            # recorded in the build report (name of the original caption field)
MAX_LEN = 64                                         # default tokenizer truncation; long-sequence captions use --max-len 256
DIM = 768


_W: dict = {}                                        # per-process globals of the workers


def _init_worker(model_name, npy_path, shape, device, threads, max_len=MAX_LEN):
    """Each worker loads the model and opens the memmap once. Parallelism is across **data** (processes),
    not intra-op threads -- the latter scale poorly for transformer inference on CPU."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(threads)
    _W["tok"] = AutoTokenizer.from_pretrained(model_name)
    m = AutoModel.from_pretrained(model_name).eval()
    for q in m.parameters():
        q.requires_grad = False
    _W["model"] = m
    _W["arr"] = np.lib.format.open_memmap(npy_path, mode="r+")
    _W["shape"] = shape
    _W["device"] = device
    _W["max_len"] = int(max_len)                     # passed explicitly, not inherited from module globals via fork


def _run_token(job) -> int:
    """A chunk of texts -> per-token vectors, written into its section of the memmap (sections are disjoint)."""
    import torch
    texts, lens, slices, bs = job
    tok, model = _W["tok"], _W["model"]
    arr = _W["arr"]
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            chunk = texts[i:i + bs]
            enc = tok(chunk, padding=True, truncation=True, max_length=_W["max_len"],
                      return_tensors="pt")
            h = model(**enc).last_hidden_state.float().numpy()
            for j in range(len(chunk)):
                L = int(lens[i + j])
                b, e = slices[i + j]
                arr[b:e] = h[j, :L]
    arr.flush()
    return len(texts)


def _run_sent(job) -> int:
    """A chunk of texts -> one vector per sentence (mean pooling + L2), written into its rows of the (N,768) array."""
    import torch
    texts, row0, bs = job
    tok, model, arr = _W["tok"], _W["model"], _W["arr"]
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], padding=True, truncation=True,
                      max_length=_W["max_len"], return_tensors="pt")
            h = model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).expand(h.size()).float()
            pooled = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            arr[row0 + i: row0 + i + len(pooled)] = pooled.float().numpy()
    arr.flush()
    return len(texts)


def _chunks(n: int, w: int):
    """Split [0,n) into w contiguous intervals."""
    edges = np.linspace(0, n, w + 1).astype(int)
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]


def _need(p: Path, what: str) -> Path:
    if not p.exists():
        raise FileNotFoundError(f"{what} does not exist: {p}")
    return p


def _sha_file(p: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def load_texts(limit: int | None, texts_file: str | Path | None = None) -> list[str]:
    """Unique texts of ``texts_file`` (one per line, empty lines skipped), **sorted into a fixed order**,

    so that a rerun on any machine gives the same index; ``limit`` truncates after sorting.
    All text caches of this repository (event texts, captions, slot texts) are built by this one implementation,
    so that their encodings cannot drift apart.
    """
    raw = _need(Path(texts_file), "texts-file").read_text().splitlines()
    texts = sorted({t for t in (x.strip() for x in raw) if t})
    return texts[:limit] if limit else texts


def build(out: Path, batch_size: int, limit: int | None, device: str,
          workers: int, threads: int, texts_file: str | Path | None = None,
          skip_sent: bool = False) -> dict:
    """``skip_sent=True`` builds only the token embeddings and skips the MPNet sentence embeddings and their 4 assertions
    (for caches whose consumers use token embeddings only; saves a 420 MB model download)."""
    from transformers import AutoTokenizer

    texts = load_texts(limit, texts_file)
    n = len(texts)
    rep: dict = {"n_texts": n, "text_field": TEXT_FIELD, "max_len": MAX_LEN,
                 "batch_size": batch_size, "device": device,
                 "workers": workers, "threads_per_worker": threads}
    t0 = time.time()

    # ---------- 1. token embeddings (DistilBERT, per token) ----------
    tok = AutoTokenizer.from_pretrained(TOKEN_MODEL)
    lens = np.empty(n, dtype=np.int64)
    for i in range(0, n, 4096):
        enc = tok(texts[i:i + 4096], truncation=True, max_length=MAX_LEN)
        lens[i:i + 4096] = [len(x) for x in enc["input_ids"]]
    ends = np.cumsum(lens)
    slices = np.stack([ends - lens, ends], axis=1).astype(np.int64)
    total_tok = int(ends[-1])
    rep["n_tokens"] = total_tok
    rep["token_len"] = {"mean": round(float(lens.mean()), 2), "max": int(lens.max())}

    tdir = out / "token_embeddings"
    tdir.mkdir(parents=True, exist_ok=True)
    tmp = tdir / (TOKEN_MODEL + ".npy.tmp")
    np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32,
                              shape=(total_tok, DIM)).flush()
    t1 = time.time()
    jobs = [(texts[a:b], lens[a:b], slices[a:b], batch_size) for a, b in _chunks(n, workers)]
    done = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                             initargs=(TOKEN_MODEL, str(tmp), (total_tok, DIM),
                                       device, threads, MAX_LEN)) as ex:
        for k in ex.map(_run_token, jobs):
            done += k
            print(f"  token {done:,}/{n:,}  {time.time()-t1:.0f}s", flush=True)
    os.replace(tmp, tdir / (TOKEN_MODEL + ".npy"))
    np.save(tdir / (TOKEN_MODEL + "_slice.npy"), slices)
    (tdir / (TOKEN_MODEL + "_index.json")).write_text(
        json.dumps({t: i for i, t in enumerate(texts)}, ensure_ascii=False))
    rep["token_seconds"] = round(time.time() - t1, 1)

    # ---------- 2. sentence embeddings (MPNet, one per sentence) ----------
    sdir = base = sent = None
    if skip_sent:
        rep["sent_skipped"] = True
    else:
        sdir = out / "sent_embeddings" / os.path.dirname(SENT_MODEL)
        sdir.mkdir(parents=True, exist_ok=True)
        base = os.path.basename(SENT_MODEL)
        stmp = sdir / (base + ".npy.tmp")
        np.lib.format.open_memmap(stmp, mode="w+", dtype=np.float32, shape=(n, DIM)).flush()
        t2 = time.time()
        sjobs = [(texts[a:b], a, batch_size) for a, b in _chunks(n, workers)]
        done = 0
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 initargs=(SENT_MODEL, str(stmp), (n, DIM),
                                           device, threads, MAX_LEN)) as ex:
            for k in ex.map(_run_sent, sjobs):
                done += k
                print(f"  sent  {done:,}/{n:,}  {time.time()-t2:.0f}s", flush=True)
        os.replace(stmp, sdir / (base + ".npy"))
        (sdir / (base + "_index.json")).write_text(
            json.dumps({t: i for i, t in enumerate(texts)}, ensure_ascii=False))
        rep["sent_seconds"] = round(time.time() - t2, 1)

    # ---------- 3. hard assertions ----------
    tnpy = tdir / (TOKEN_MODEL + ".npy")
    chk = np.load(tnpy, mmap_mode="r")
    if not skip_sent:
        sent = np.load(sdir / (base + ".npy"), mmap_mode="r")
    A = {}
    A["token array shape correct"] = bool(chk.shape == (total_tok, DIM) and chk.dtype == np.float32)
    A["slices contiguous without gaps"] = bool(
        (slices[:, 0] == np.concatenate([[0], ends[:-1]])).all()
        and int(slices[-1, 1]) == total_tok)
    A["slice length == token length"] = bool(((slices[:, 1] - slices[:, 0]) == lens).all())
    A["token values finite (first and last 4096 rows)"] = bool(
        np.isfinite(np.asarray(chk[:4096])).all() and np.isfinite(np.asarray(chk[-4096:])).all())
    A["no all-zero token rows (no missed writes by parallel chunks)"] = bool(
        (np.abs(np.asarray(chk[::max(1, total_tok // 20000)])).sum(1) > 0).all())
    if not skip_sent:
        A["sent shape correct"] = bool(sent.shape == (n, DIM) and sent.dtype == np.float32)
        A["sent L2-normalised"] = bool(
            np.allclose(np.linalg.norm(np.asarray(sent), axis=1), 1.0, atol=1e-4))
        A["sent values finite"] = bool(np.isfinite(np.asarray(sent)).all())
    A["index entries == number of texts"] = bool(
        len(json.loads((tdir / (TOKEN_MODEL + "_index.json")).read_text())) == n)
    if not skip_sent:
        A["token and sent use the same text order"] = bool(
            json.loads((tdir / (TOKEN_MODEL + "_index.json")).read_text())
            == json.loads((sdir / (base + "_index.json")).read_text()))
    A["read-back probe (recomputed == stored, value by value)"] = _probe(texts, lens, slices, chk, tok, device, threads)
    rep["assertions"] = A
    rep["failed"] = [k for k, v in A.items() if not v]
    rep["bytes"] = {"token_npy": tnpy.stat().st_size}
    if not skip_sent:
        rep["bytes"]["sent_npy"] = (sdir / (base + ".npy")).stat().st_size
    rep["seconds"] = round(time.time() - t0, 1)
    rep["status"] = "ok" if not rep["failed"] else "error"
    rep["exit_code"] = EXIT_OK if not rep["failed"] else EXIT_ERROR
    rep["tool"] = "build_text_embeddings"
    return rep


def _probe(texts, lens, slices, arr, tok, device, threads=1) -> bool:
    """Run 3 texts through DistilBERT again and compare with the stored values value by value.
    Checking shapes without values checks nothing -- the model must really be run again here."""
    import torch
    from transformers import AutoModel
    m = AutoModel.from_pretrained(TOKEN_MODEL).eval().to(device)
    prev = torch.get_num_threads(); torch.set_num_threads(threads)   # same thread count as the workers
    ok = True
    for i in (0, len(texts) // 2, len(texts) - 1):
        enc = tok([texts[i]], truncation=True, max_length=MAX_LEN,
                  return_tensors="pt").to(device)
        with torch.no_grad():
            h = m(**enc).last_hidden_state[0].float().cpu().numpy()
        b, e = slices[i]
        ok &= bool(np.array_equal(h[:int(lens[i])], np.asarray(arr[b:e])))
    del m
    torch.set_num_threads(prev)
    return ok


def main() -> int:
    global MAX_LEN                                   # --max-len overrides the module constant (used by the length statistics / read-back probe of the main process)
    ap = argparse.ArgumentParser(description="Precompute the two frozen text embedding sets of TMR")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--limit", type=int, default=None, help="process only the first N unique texts (smoke run)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--threads-per-worker", type=int, default=1)
    ap.add_argument("--texts-file", required=True, help="texts to embed, one per line (deduplicated and sorted here)")
    ap.add_argument("--skip-sent", action="store_true",
                    help="build only the token embeddings, skip the MPNet sentence embeddings")
    ap.add_argument("--max-len", type=int, default=MAX_LEN,
                    help="tokenizer truncation length; default 64 (long-sequence captions: up to 168 tokens, use 256)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    MAX_LEN = int(a.max_len)
    out = Path(a.out_dir)

    def emit(d):
        print(json.dumps(d, ensure_ascii=False) if a.json
              else json.dumps(d, indent=2, ensure_ascii=False))
    try:
        if a.dry_run:
            texts = load_texts(a.limit, a.texts_file)
            emit({"tool": "build_text_embeddings", "status": "ok", "dry_run": True,
                  "out_dir": str(out), "n_texts": len(texts),
                  "texts_file": a.texts_file, "skip_sent": bool(a.skip_sent),
                  "token_model": TOKEN_MODEL,
                  "sent_model": None if a.skip_sent else SENT_MODEL,
                  "batch_size": a.batch_size, "exit_code": EXIT_OK})
            return EXIT_OK
        out.mkdir(parents=True, exist_ok=True)
        rep = build(out, a.batch_size, a.limit, a.device,
                    a.workers, a.threads_per_worker,
                    texts_file=a.texts_file, skip_sent=bool(a.skip_sent))
        (out / "manifest.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
        (out / "run_meta.json").write_text(json.dumps({
            "created_by": "scripts/build_text_cache.py", "argv": sys.argv,
            "host": socket.gethostname(), "python": sys.executable,
            "timestamp": datetime.now(timezone.utc).isoformat()}, indent=2, ensure_ascii=False))
        emit(rep)
        return rep["exit_code"]
    except FileNotFoundError as e:
        emit({"tool": "build_text_embeddings", "status": "error",
              "error_type": "MissingInputError", "error": str(e), "exit_code": EXIT_MISSING})
        return EXIT_MISSING
    except Exception as e:
        emit({"tool": "build_text_embeddings", "status": "error",
              "error_type": type(e).__name__, "error": str(e), "exit_code": EXIT_ERROR})
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
