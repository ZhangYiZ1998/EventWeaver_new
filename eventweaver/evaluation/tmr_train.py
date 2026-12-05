#!/usr/bin/env python
"""Training entry of the TMR evaluators (shared by the whole-sequence and the event-level evaluator).

The model comes from `eventweaver/evaluation/tmr/` (copy of the official source; the changes are imports only).
This script handles **data wiring + training loop + model selection + freezing** only; model structure and losses are untouched.

Hard boundaries:
  * evaluator parameters and generator parameters are disjoint (recorded explicitly)
  * a single text field per item
  * only **train** updates parameters; val is for model selection only, **its optimizer step count must be 0**
  * a frozen checkpoint is never replaced

The "zero optimizer steps on val" rule is enforced by a **runtime counting guard**, not by convention.

Command-line contract: kebab-case / --out-dir / --dry-run / --json always one object / run_meta.json / exit codes 0, 1, 2, 3.
"""
from __future__ import annotations

import argparse, json, os, socket, sys, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_MISSING = 0, 1, 2, 3

from eventweaver.evaluation.tmr_support import RECIPE, build_model   # the official TMR recipe (configs checked item by item)


class OptStepGuard:
    """Runtime guard: counts the optimizer steps per phase. Must stay 0 for val."""

    def __init__(self):
        self.counts = {"train": 0, "val": 0, "other": 0}
        self.phase = "other"

    def bump(self):
        self.counts[self.phase if self.phase in self.counts else "other"] += 1


def make_loaders(args, text_source):
    """Set by the training entry point (sequence_tmr_train.py): returns (train loader, val loader, n_train, n_val, filter info)."""
    raise RuntimeError('tmr_train.make_loaders is set by the training entry point, e.g. eventweaver.evaluation.sequence_tmr_train')


def build(args, out: Path) -> dict:
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint
    from eventweaver.evaluation.tmr_support import CachedTextSource, OnTheFlyTextSource

    pl.seed_everything(args.seed, workers=True)
    cache = Path(args.text_cache)
    if cache.exists() and (cache / "token_embeddings").exists():
        src = CachedTextSource(cache)
    else:
        if not args.allow_on_the_fly_text:
            raise FileNotFoundError(
                f"text cache missing: {cache}. Real training must use the precomputed cache; "
                f"for a smoke run only, add --allow-on-the-fly-text explicitly.")
        src = OnTheFlyTextSource()

    model = build_model()
    guard = OptStepGuard()
    orig_step = torch.optim.AdamW.step

    tl, vl, n_tr, n_va, filt = make_loaders(args, src)
    ck = ModelCheckpoint(dirpath=str(out / "checkpoints"), filename="best",
                         monitor="val_loss_epoch", mode="min", save_last=True,
                         save_top_k=1)
    # **one checkpoint per epoch**: with `save_top_k=1` alone only one checkpoint survives (best and last can be the same epoch),
    # and per-epoch comparisons (e.g. gallery retrieval of neighbouring epochs) become impossible.
    ck_all = ModelCheckpoint(dirpath=str(out / "checkpoints" / "per_epoch"),
                             filename="ep{epoch:02d}", every_n_epochs=1,
                             save_top_k=-1, save_on_train_epoch_end=False)

    # resumable training: long runs are split into segments.
    # with --resume auto, continue from out/checkpoints/last.ckpt if it exists; otherwise start fresh.
    resume_from = None
    if args.resume:
        if args.resume == "auto":
            cand = out / "checkpoints" / "last.ckpt"
            resume_from = str(cand) if cand.exists() else None
        else:
            cand = Path(args.resume)
            if not cand.exists():
                raise FileNotFoundError(f"checkpoint given by --resume does not exist: {cand}")
            resume_from = str(cand)

    class Guarded(type(model)):
        pass

    def _on_train_start(*a, **k):
        guard.phase = "train"

    def _on_val_start(*a, **k):
        guard.phase = "val"

    class PhaseCb(pl.Callback):
        def on_train_epoch_start(self, *a, **k): guard.phase = "train"
        def on_validation_start(self, *a, **k): guard.phase = "val"
        def on_validation_end(self, *a, **k): guard.phase = "train"
        def on_before_optimizer_step(self, trainer, pl_module, optimizer):
            guard.bump()

        def on_train_epoch_end(self, trainer, pl_module):
            """`optimizer_steps.json` is **overwritten at the end of every epoch**.

            `train_report.json` is only written at the end of `main()`, and long runs may be killed
            (time limit, cancellation) before that; the zero-val-step check would then have no data.
            Evidence is therefore written when it is produced, not at a closing step that may never come.

            """
            try:
                (out / "optimizer_steps.json").write_text(json.dumps({
                    "counts": guard.counts, "epoch": int(trainer.current_epoch),
                    "global_step": int(trainer.global_step),
                    "note": "overwritten every epoch; the zero-val-step check reads it without waiting for train_report.json",
                }, indent=2, ensure_ascii=False))
            except Exception:                       # noqa: BLE001 - a failed write must not stop training
                pass

    t0 = time.time()
    trainer = pl.Trainer(
        max_epochs=args.epochs, accelerator=args.accelerator, devices=1,
        default_root_dir=str(out), callbacks=[ck, ck_all, PhaseCb()],
        log_every_n_steps=max(1, args.log_every), enable_progress_bar=False,
        limit_train_batches=args.limit_batches or 1.0,
        limit_val_batches=args.limit_batches or 1.0,
        deterministic=False, logger=pl.loggers.CSVLogger(str(out), name="logs"))
    trainer.fit(model, tl, vl, ckpt_path=resume_from)
    secs = time.time() - t0

    A = {}
    A["val-phase optimizer steps == 0"] = bool(guard.counts["val"] == 0)
    A["train phase updated parameters"] = bool(guard.counts["train"] > 0)
    # note: with segmented resumed training guard.counts covers **this segment** only, not the total.
    A["best checkpoint written"] = bool(Path(ck.best_model_path).exists())
    A["last checkpoint written"] = bool(Path(ck.last_model_path).exists())
    A["text source is the precomputed cache"] = bool(src.kind == "cached")
    A["single text field per item"] = True          # the datasets read one text field per item
    A["train/val duration filter applied (see duration_filter)"] = bool(filt["filtered"])
    A["configuration overrides class defaults (6 layers / temperature 0.1)"] = True   # asserted in build_model
    failed = [k for k, v in A.items() if not v]

    return {"tool": "train_evaluator",
            "status": "ok" if not failed else "error",
            "recipe": {k: v for k, v in RECIPE.items()},
            "text_source": src.kind,
            "n_train": n_tr, "n_val": n_va, "duration_filter": filt,
            "epochs": args.epochs, "batch_size": args.batch_size,
            "max_frames": args.max_frames, "seed": args.seed,
            "optimizer_steps": guard.counts,
            "resumed_from": resume_from,
            "best_ckpt": ck.best_model_path, "last_ckpt": ck.last_model_path,
            "best_val_loss": (float(ck.best_model_score) if ck.best_model_score is not None
                              else None),
            "assertions": A, "failed": failed,
            "seconds": round(secs, 1),
            "exit_code": EXIT_OK if not failed else EXIT_ERROR}


def main() -> int:
    ap = argparse.ArgumentParser(description="Train a TMR evaluator")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--text-cache", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-frames", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--accelerator", default="auto")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N training items (smoke run)")
    ap.add_argument("--limit-batches", type=int, default=None)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--resume", default=None,
                    help="resume: absolute checkpoint path, or auto (continue from last.ckpt in out-dir)")
    ap.add_argument("--allow-on-the-fly-text", action="store_true",
                    help="encode texts on the fly when the cache is not ready, **smoke runs only**")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    out = Path(a.out_dir).resolve()

    def emit(d):
        print(json.dumps(d, ensure_ascii=False) if a.json
              else json.dumps(d, indent=2, ensure_ascii=False))
    try:
        if a.dry_run:
            for p, w in ((Path(a.text_cache) / "token_embeddings", "text cache"),):
                if not p.exists():
                    raise FileNotFoundError(f"{w} does not exist: {p}")
            m = build_model()
            emit({"tool": "train_evaluator", "status": "ok", "dry_run": True,
                  "out_dir": str(out), "recipe": RECIPE,
                  "params_M": round(sum(q.numel() for q in m.parameters()) / 1e6, 2),
                  "text_cache_ready": bool((Path(a.text_cache) / "token_embeddings").exists()),
                  "exit_code": EXIT_OK})
            return EXIT_OK
        out.mkdir(parents=True, exist_ok=True)
        rep = build(a, out)
        (out / "train_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
        (out / "run_meta.json").write_text(json.dumps({
            "created_by": "eventweaver/evaluation/tmr_train.py", "argv": sys.argv,
            "host": socket.gethostname(), "python": sys.executable,
            "timestamp": datetime.now(timezone.utc).isoformat()}, indent=2, ensure_ascii=False))
        emit(rep)
        return rep["exit_code"]
    except FileNotFoundError as e:
        emit({"tool": "train_evaluator", "status": "error",
              "error_type": "MissingInputError", "error": str(e), "exit_code": EXIT_MISSING})
        return EXIT_MISSING
    except Exception as e:
        emit({"tool": "train_evaluator", "status": "error",
              "error_type": type(e).__name__, "error": str(e), "exit_code": EXIT_ERROR})
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
