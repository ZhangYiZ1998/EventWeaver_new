"""Functions of the frozen whole-sequence TMR evaluator used by eventweaver.evaluation.sequence_tmr, copied unchanged
from the paper's evaluator code (model recipe and construction, checkpoint loading, embedding, on-the-fly text encoding,
batching, FID / diversity / distance helpers, seed derivation), and shard_rows() for the release data layout."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from eventweaver import paths as _paths


def shard_rows(shards):
    """{key: row} of the given long-sequence shards (e.g. base_test, adapt_test), in shard order and, within a shard, in
    source_row order -- the rows and order of each shard's own index -- rebuilt from the long-sequence index; row['_split']
    is the shard name."""
    by = {s: [] for s in shards}
    for sp in ('train', 'val', 'test'):
        with (_paths.data_root() / f'datasets/long_sequence/{sp}/index.jsonl').open() as f:
            for line in f:
                r = json.loads(line)
                if r['source_shard'] in by:
                    by[r['source_shard']].append(r)
    rows = {}
    for s in shards:
        rs = sorted(by[s], key=lambda r: r['source_row'])
        if [r['source_row'] for r in rs] != list(range(len(rs))):
            raise ValueError(f'shard {s}: index rows are not 0..n-1')
        for r in rs:
            rows[r['key']] = dict(r, _split=s)
    return rows


RECIPE = dict(latent_dim=256, ff_size=1024, num_layers=6, num_heads=4,
              dropout=0.1, activation="gelu", vae=True,
              temperature=0.1, threshold_selfsim=0.8,
              threshold_selfsim_metrics=0.95, lr=1e-4,
              lmd={"recons": 1.0, "latent": 1.0e-5, "kl": 1.0e-5, "contrastive": 0.1},
              motion_nfeats=141, text_nfeats=768)


def build_model():
    """Built according to the official configs/model/{tmr,temos}.yaml. **Class defaults are not used**:
    the upstream TMR temperature defaults to 0.7 and the num_layers of ACTORStyleEncoder to 4;
    the official configuration overrides them with 0.1 and 6, and following the defaults would silently give a non-official configuration."""
    from eventweaver.evaluation.tmr.actor import ACTORStyleEncoder, ACTORStyleDecoder
    from eventweaver.evaluation.tmr.tmr import TMR
    k = dict(latent_dim=RECIPE["latent_dim"], ff_size=RECIPE["ff_size"],
             num_layers=RECIPE["num_layers"], num_heads=RECIPE["num_heads"],
             dropout=RECIPE["dropout"], activation=RECIPE["activation"])
    me = ACTORStyleEncoder(nfeats=RECIPE["motion_nfeats"], vae=RECIPE["vae"], **k)
    te = ACTORStyleEncoder(nfeats=RECIPE["text_nfeats"], vae=RECIPE["vae"], **k)
    md = ACTORStyleDecoder(nfeats=RECIPE["motion_nfeats"], **k)
    m = TMR(motion_encoder=me, text_encoder=te, motion_decoder=md, vae=RECIPE["vae"],
            lmd=RECIPE["lmd"], lr=RECIPE["lr"],
            temperature=RECIPE["temperature"],
            threshold_selfsim=RECIPE["threshold_selfsim"],
            threshold_selfsim_metrics=RECIPE["threshold_selfsim_metrics"])
    # checked right after construction: did the configuration really override the class defaults
    assert len(me.seqTransEncoder.layers) == RECIPE["num_layers"]
    assert len(te.seqTransEncoder.layers) == RECIPE["num_layers"]
    assert len(md.seqTransDecoder.layers) == RECIPE["num_layers"]
    assert m.contrastive_loss_fn.temperature == RECIPE["temperature"]
    assert m.lmd == RECIPE["lmd"] and m.lr == RECIPE["lr"]
    return m


def load_model(ckpt: Path):
    m = build_model()
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    missing, unexpected = m.load_state_dict(sd, strict=False)
    m.eval()
    return m, {"missing": len(missing), "unexpected": len(unexpected)}


@torch.no_grad()
def embed(model, ds, ids, batch_size=64, tag="embed", every=60.0):
    """Returns (motion_emb, text_emb, sent_emb), all with sample_mean=True (mu, deterministic).

    **Prints a progress line every `every` seconds.** This loop is the slowest part of the script;
    without progress output, long silent stretches cannot be told apart from a hang.
    """
    me, te, se = [], [], []
    pos = {s: i for i, s in enumerate(ds.ids)}
    n, t0, last = len(ids), time.time(), time.time()
    for i in range(0, n, batch_size):
        items = [ds[pos[s]] for s in ids[i:i + batch_size]]
        b = collate(items)
        me.append(model.encode(b["motion_x_dict"], modality="motion", sample_mean=True))
        te.append(model.encode(b["text_x_dict"], modality="text", sample_mean=True))
        se.append(b["sent_emb"])
        if time.time() - last >= every:
            done = min(i + batch_size, n); el = time.time() - t0
            print(f"  [{tag}] {done}/{n} ({done / n:.1%})  elapsed {el / 60:.1f} min  "
                  f"remaining about {el / max(done, 1) * (n - done) / 60:.1f} min", flush=True)
            last = time.time()
    return (torch.cat(me).numpy(), torch.cat(te).numpy(), torch.cat(se).numpy())


DIM = 141


TEXT_DIM = 768


class OnTheFlyTextSource:
    """On-the-fly encoding. **Only for smoke runs before the cache exists**; real training must use CachedTextSource:
    DistilBERT inside dataloader workers manages only about 50 texts per second, too slow to feed training."""

    kind = "on_the_fly"

    def __init__(self, token_model: str = "distilbert-base-uncased",
                 sent_model: str = "sentence-transformers/all-mpnet-base-v2",
                 max_len: int = 64):
        from eventweaver.evaluation.tmr.text_encoder import TextToEmb
        self.tok = TextToEmb(token_model, mean_pooling=False, device="cpu")
        self.sent = TextToEmb(sent_model, mean_pooling=True, device="cpu")
        self.max_len = max_len

    def __call__(self, text: str):
        d = self.tok(text)
        return d["x"][: self.max_len].float(), self.sent(text).float()


def collate(items: list[dict]) -> dict:
    """Zero-pad to the longest in the batch and build a bool mask. The official encoder uses `src_key_padding_mask=~mask`."""
    B = len(items)
    Tm = max(int(it["motion"].shape[0]) for it in items)
    Lt = max(int(it["text"].shape[0]) for it in items)
    mx = torch.zeros(B, Tm, DIM, dtype=torch.float32)
    mm = torch.zeros(B, Tm, dtype=torch.bool)
    tx = torch.zeros(B, Lt, TEXT_DIM, dtype=torch.float32)
    tm = torch.zeros(B, Lt, dtype=torch.bool)
    se = torch.zeros(B, TEXT_DIM, dtype=torch.float32)
    for i, it in enumerate(items):
        t_, l_ = int(it["motion"].shape[0]), int(it["text"].shape[0])
        mx[i, :t_] = it["motion"]; mm[i, :t_] = True
        tx[i, :l_] = it["text"];   tm[i, :l_] = True
        se[i] = it["sent"]
    # keys aligned with collate_x_dict of the upstream src/data/collate.py: {"x", "length", "mask"}
    return {"motion_x_dict": {"x": mx, "length": [int(it["motion"].shape[0]) for it in items],
                              "mask": mm},
            "text_x_dict": {"x": tx, "length": [int(it["text"].shape[0]) for it in items],
                            "mask": tm},
            "sent_emb": se,
            "sample_id": [it["sample_id"] for it in items]}


EVAL_MAX_FRAMES = 300


def euclidean_pairs(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise paired Euclidean distances (equivalent to the upstream `euclidean_distance_matrix(...).trace()`).

    The upstream builds the NxN matrix and takes the diagonal; at N=69,837 that is 18 GiB, while only the diagonal is needed.
    Intermediates growing quadratically with the dataset size are never materialised.
    """
    assert a.shape == b.shape, (a.shape, b.shape)
    return np.sqrt(np.maximum(((a - b) ** 2).sum(axis=1), 0.0))


def l2norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def activation_stats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return x.mean(axis=0), np.cov(x, rowvar=False)


def frechet_distance(mu1, s1, mu2, s2, eps: float = 1e-6) -> float:
    """Same formula as the upstream `calculate_frechet_distance` (Dougal Sutherland's stable version)."""
    from scipy import linalg
    diff = np.atleast_1d(mu1) - np.atleast_1d(mu2)
    covmean, _ = linalg.sqrtm(np.atleast_2d(s1).dot(np.atleast_2d(s2)), disp=False)
    if not np.isfinite(covmean).all():
        off = np.eye(s1.shape[0]) * eps
        covmean = linalg.sqrtm((s1 + off).dot(s2 + off))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


def fid_split_half(X: np.ndarray, h1: np.ndarray, h2: np.ndarray) -> dict:
    """FID between two halves of the GT = finite-sample floor. **With a sample-size gate.**

    FID estimates a DxD covariance. With `n <= D` the covariance is **necessarily singular**; `sqrtm` still returns a number,
    but it is meaningless -- measured n=128 / D=256 gives 447.9, while the full set gives a small value.
    The API does not fail; it silently returns garbage.
    So no number is returned here, but `null` + an explicit reason.
    """
    D = X.shape[1]
    n = int(min(len(h1), len(h2)))
    out: dict[str, object] = {"n_per_half": n, "dim": D,
                              "note": "the FID between two GT halves is the finite-sample **floor**, not 0; "
                                      "a model's FID must be clearly above it to indicate a real gap."}
    if n <= D:
        out["gt_split_half_floor"] = None
        out["invalid_reason"] = (f"{n} items per half <= embedding dimension {D}: the covariance matrix is singular, "
                                 f"the FID value is meaningless. Requires n > {D} (recommended >= {10 * D}).")
        return out
    out["gt_split_half_floor"] = round(frechet_distance(*activation_stats(X[h1]),
                                                        *activation_stats(X[h2])), 4)
    if n < 10 * D:
        out["warning"] = (f"{n} items per half < 10 x dimension {10 * D}: the covariance estimate is noisy, "
                          f"so the floor itself has considerable variance; compare across runs with care.")
    return out


def diversity(x: np.ndarray, times: int, rng: np.random.Generator) -> float:
    """The upstream `calculate_diversity`: mean Euclidean distance of random pairs."""
    if x.shape[0] <= times:
        return float("nan")
    i = rng.choice(x.shape[0], times, replace=False)
    j = rng.choice(x.shape[0], times, replace=False)
    return float(np.linalg.norm(x[i] - x[j], axis=1).mean())


def derive_seed(*parts: object) -> int:
    """Seed derivation stable across processes. **The built-in hash() is not used** (salted per process via PYTHONHASHSEED)."""
    h = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(h[:8], "little") % (2 ** 63)


class CachedTextSource:
    """Precomputed cache in the official format. TokenEmbeddings / SentenceEmbeddings unchanged."""

    kind = "cached"

    def __init__(self, cache_dir: str | Path,
                 token_model: str = "distilbert-base-uncased",
                 sent_model: str = "sentence-transformers/all-mpnet-base-v2"):
        from eventweaver.evaluation.tmr.text import TokenEmbeddings, SentenceEmbeddings
        cache_dir = str(cache_dir)
        self.tok = TokenEmbeddings(path=cache_dir, modelname=token_model, preload=True)
        self.sent = SentenceEmbeddings(path=cache_dir, modelname=sent_model, preload=True)

    def __call__(self, text: str):
        d = self.tok.get_embedding(text)
        return d["x"].float(), self.sent.get_embedding(text).float()
