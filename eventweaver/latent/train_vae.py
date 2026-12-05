"""Six-part VAE training: capacity pilot and real training.

Uses
----
1. **pilot**: compare different ``latent_dim`` (and optionally ``width``) under a **fixed budget of optimiser steps**,
   choosing one shared ``D`` from reconstruction / geometry / root diagnostics.
2. **real training**: train the chosen configuration to convergence; the six frozen VAEs are then used by the part-latent generators.

Fair comparison
------------
every pilot configuration is **identical except for the swept hyperparameter**: same seed, steps, data order, batch size,
optimiser and schedule. The budget is in **steps**, not epochs, because configurations differ in time per step,
and comparing by epoch would give faster configurations more updates.

Training recipe
--------
Defaults from upstream ``conf/train_ae.yaml`` and ``train/train_ae.py``:
``AdamW(betas=(0.9,0.99), weight_decay=0.0)``, ``lr=2e-4``, linear warmup over 2000 steps,
``MultiStepLR([150000,250000], 0.1)``, ``clip_grad_norm=1.0``, ``l1_smooth`` reconstruction,
``kl_weight=0.01`` with a warmup of 2000 steps.
``betas`` is not the PyTorch default ``(0.9,0.999)`` -- using the default once made the val loss grow 200 times.

Usage (absolute paths; the working directory of a SLURM job differs from an interactive one)::

    python -m eventweaver.latent.train_vae --out-dir <abs> --latent-dim 32 --max-steps 20000

The motion source is HumanML3D motion16 (:func:`build_store`); a VAE trained this way is a HumanML3D variant,
not the released ``part_vae.pt``, which was trained on a larger motion corpus that is not part of this release.
    python -m eventweaver.latent.train_vae --out-dir <abs> --dry-run          # only checks environment and assets
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from eventweaver import paths as _paths  # noqa: E402

# The released part_vae.pt was trained under length contract v1 (W_MAX = 192, four buckets).
VAE_CONTRACT = Path(__file__).resolve().parent / "configs" / "length_contract_vae_v1.yaml"

from eventweaver.latent import diagnostics as dg  # noqa: E402
from eventweaver.data.humanml3d_store import HumanML3DStore  # noqa: E402
from eventweaver.latent.distributed import setup_distributed  # noqa: E402
from eventweaver.latent.feat_norm import load_feat141_norm  # noqa: E402
from eventweaver.latent.data import (  # noqa: E402
    DiscreteBucketBatchSampler,
    DistributedBucketBatchSampler, LengthContract, MotionWindowDataset, collate_windows,
)
from eventweaver.latent.part_split import PART_ORDER, load_part_split  # noqa: E402
from eventweaver.latent.six_part_vae import SixPartCausalVAE, SixPartVAEConfig  # noqa: E402
from eventweaver.latent.upstream_bridge import verify_upstream  # noqa: E402
from eventweaver.latent.vae_loss import VAELossConfig, six_part_vae_loss  # noqa: E402

FK_ASSETS = _paths.smpl_dir() / "smpl_fk_assets.npz"   # built by scripts/build_smpl_fk_assets.py


def build_store():
    """Motion source of the VAE windows: HumanML3D motion16 (:mod:`eventweaver.data.humanml3d_store`)."""
    return HumanML3DStore()

log = logging.getLogger("train_part_vae")


# ----------------------------------------------------------------- arguments
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, required=True, help="output directory (absolute path)")
    p.add_argument("--length-contract", type=Path, default=VAE_CONTRACT,
                   help="length contract (default: v1, as used for the released weights)")
    # swept hyperparameters
    p.add_argument("--latent-dim", type=int, default=32, help="latent width D per part")
    p.add_argument("--width", type=int, default=256, help="internal width of encoder / decoder")
    p.add_argument("--depth", type=int, default=3)
    # budget (steps, not epochs)
    p.add_argument("--max-steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--eval-batches", type=int, default=16, help="number of val batches per diagnostic")
    p.add_argument("--log-every", type=int, default=200)
    # training recipe (defaults follow upstream)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup-iter", type=int, default=2000)
    p.add_argument("--milestones", type=int, nargs="*", default=[150000, 250000])
    p.add_argument("--lr-decay", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--recons-loss", type=str, default="l1_smooth", choices=["l1_smooth", "l1", "l2"])
    p.add_argument("--kl-weight", type=float, default=0.01)
    p.add_argument("--kl-warmup-iter", type=int, default=2000)
    # other
    p.add_argument("--early-stop-patience", type=int, default=0,
                   help="stop after this many evals without improvement; 0 = off. **Monitors val recon, not train loss**")
    p.add_argument("--early-stop-min-delta", type=float, default=1e-4,
                   help="relative improvement threshold: (best-cur)/best must exceed it to count as improvement")
    p.add_argument("--feat-norm", type=Path, default=None,
                   help="per-channel mean/std of 141-D; defaults to the released 141-D normalisation statistics")
    p.add_argument("--no-feat-norm", action="store_true",
                   help="disable feature normalisation. **Ablation only** -- without it the velocity channels are drowned by scale, "
                        "and root drift falls back to the zero-model level (measured ratio 1.08-1.30)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=16,
                   help="measured 8->16: first 100 steps 1.557->0.707 s/step (DiT, same seed and batches)")
    p.add_argument("--resume", type=Path, default=None,
                   help="resume from last.pt. **Required for segmented training** (e.g. 1 h time limit per segment)")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dry-run", action="store_true", help="only check environment / assets / configuration, no training")
    return p


# ----------------------------------------------------------------- utilities
def recipe_table(a: argparse.Namespace) -> str:
    """Training recipe compared item by item with upstream (done before the first training of a migrated model)."""
    rows = [
        # upstream `train/train_ae.py:217-253`: accum=2 **splits batch_size=256 into two micro-batches of 128**
        # before optimizer.step(), it does not accumulate to 512. So the upstream **effective batch = 256**.
        ("batch (per GPU x GPUs = global)", f"{a.batch_size}x{a.world_size}={a.batch_size*a.world_size}",
         "256 (= batch_size, accum only splits micro-batches)",
         "same" if a.batch_size * a.world_size == 256 else
         f"**intended difference**: chosen by measured memory use; lr/warmup/milestones rescaled by "
         f"{a.batch_size*a.world_size/256:.3g}x, see --lr/--warmup-iter/--milestones"),
        # the data pipeline belongs in the table too: a first migration compared only optimiser hyperparameters and missed normalisation,
        # and root trajectory reconstruction fell below the zero-model level.
        ("feature normalisation", "per-channel z-score" if not a.no_feat_norm else "**off**",
         "per-channel z-score",
         "same" if not a.no_feat_norm else "**off**: ablation only, real training must use it"),
        ("optimizer", "AdamW", "AdamW", "same"),
        ("betas", "(0.9, 0.99)", "(0.9, 0.99)", "same (not the PyTorch default)"),
        ("weight_decay", f"{a.weight_decay}", "0.0", "same" if a.weight_decay == 0.0 else "**changed**"),
        ("lr", f"{a.lr}", "2e-4", "same" if a.lr == 2e-4 else "**changed**"),
        ("warmup", f"linear {a.warmup_iter}", "linear 2000", "same" if a.warmup_iter == 2000 else "**changed**"),
        ("scheduler", f"MultiStep{a.milestones} x{a.lr_decay}", "MultiStep[150000,250000] x0.1",
         "same" if a.milestones == [150000, 250000] else "**changed**"),
        ("grad_clip", f"{a.grad_clip}", "1.0", "same" if a.grad_clip == 1.0 else "**changed**"),
        # note: `recons_loss: l1_smooth` of the upstream `conf/train_ae.yaml`
        # is only a monitoring metric in the **validation loop** (train_ae.py:282, after ae.eval());
        # the upstream **training objective** is an optimal-sigma Gaussian NLL (models/VAE.py:490-527,
        # sigma solved per batch, `.sum()` reduction).
        ("recons_loss (training objective)", a.recons_loss, "optimal-sigma Gaussian NLL",
         "**different**: SmoothL1 + fixed kl_weight here (manual balance), "
         "adaptive sigma upstream (automatic balance). Empirically latent std is about 1.0 here, so the balance is acceptable"),
        ("root-specific loss", "none", "optimal-sigma NLL on root x 0.05",
         "**deliberately removed**: upstream uses the HumanML3D root_dim=4 indexing. "
         "root trajectories are measured to be a weak point"),
        ("KL reduction", "masked mean (independent of T/D)", "sum over (T,D), then mean over batch",
         "**different, recorded**: the scales differ by T x D, so kl_weight cannot be copied; "
         "latent std is measured to be about 1.0 here, so 0.01 is appropriate"),
        ("window sampling", "one random variable-length window per sequence per epoch (<= W_MAX frames)",
         "fixed 64-frame windows, stride 10, dense enumeration", "**intended difference**: see the length contract"),
        ("kl_weight", f"{a.kl_weight}", "0.01", "same" if a.kl_weight == 0.01 else "**changed**"),
        ("VF / Part-TMR", "none", "vf_weight=0.1", "**deliberately removed**: no Part-TMR here"),
    ]
    w = [16, 30, 30, 28]
    out = ["  " + "".join(h.ljust(x) for h, x in zip(["item", "this run", "upstream", "difference intended?"], w)),
           "  " + "-" * sum(w)]
    out += ["  " + "".join(str(c).ljust(x) for c, x in zip(r, w)) for r in rows]
    return "\n".join(out)


def normalize_batch(x: torch.Tensor, lengths: torch.Tensor, norm) -> torch.Tensor:
    """Normalise, and set padding positions to 0 **in normalised space**.

    Why a separate step: ``collate_windows`` right-pads with 0 **in raw units**.
    Padding first and normalising afterwards would turn padding into ``(0 - mean) / std`` -- channel 126 has
    ``mean~1.0, std~0.0125``, so padding becomes an extreme outlier of **-80 sigma**,
    and the encoder's latents explode (measured rot-part latent std 5597, range +-56000).
    Set to 0, padding equals the **dataset mean** in raw units, a benign in-distribution value.
    """
    if norm is None:
        return x
    m = (torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None])
    return norm(x) * m.unsqueeze(-1).to(x.dtype)


@torch.no_grad()
def evaluate(model, loader, n_batches, part_split, parents, offsets, device, loss_cfg, norm):
    """Diagnostics on val. Returns a JSON-ready dict."""
    model.eval()
    acc: dict[str, list[float]] = {}
    lat: list[dict] = []
    for i, b in enumerate(loader):
        if i >= n_batches:
            break
        x_raw = b["feat"].to(device)
        L = b["valid_frames"].to(device)
        x = normalize_batch(x_raw, L, norm)
        g = model.make_generators(0, b["sample_ids"], epoch=0)   # diagnostics fix epoch=0, reproducible
        out = model(x, g)
        # the loss is in **normalised space** (the point of normalisation);
        # physical diagnostics must be inverted to **raw units** first, otherwise "millimetres" are meaningless.
        lo = six_part_vae_loss(out.recon, x, out.mu, out.logvar, L, part_split, loss_cfg)
        rec = (norm.inverse(out.recon) if norm is not None else out.recon).float().cpu()
        tgt = x_raw.float().cpu()
        Lc = L.cpu()
        m = {"loss": float(lo.total), "recon": float(lo.recon), "kl": float(lo.kl)}
        m.update({f"geo_{k}": v for k, v in dg.rotation_geodesic_deg(rec, tgt, Lc).items()})
        m.update({f"fk_{k}": v for k, v in dg.fk_mpjpe(rec, tgt, Lc, parents, offsets).items()})
        m.update({f"root_{k}": v for k, v in dg.root_drift(rec, tgt, Lc).items()})
        m.update({f"part_recon/{k}": v for k, v in
                  dg.per_part_recon(rec, tgt, Lc, part_split).items()})
        for k, v in m.items():
            acc.setdefault(k, []).append(v)
        # **latent lengths are required**: z has only T'=L/4 positions; frame lengths would make
        # `arange(T') < frame length` always true and count the padding latents as well.
        lat.append(dg.latent_stats(out.z.float().cpu(), b["valid_latents"].cpu()))
    model.train()
    res = {k: float(np.mean(v)) for k, v in acc.items()}
    res["latent_stats"] = {
        n: {k: float(np.mean([s[n][k] for s in lat])) for k in lat[0][n]}
        for n in [*PART_ORDER, "_summary"]
    }
    return res


# ----------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)

    rank, world, local_rank = setup_distributed()
    args.world_size = world                      # for the global batch in the recipe table
    is_main = rank == 0
    if not is_main:                              # non-main ranks keep only WARNING, avoiding N copies of the log
        log.setLevel(logging.WARNING)
    if is_main:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()
        args.device = f"cuda:{local_rank}"
        log.warning("DDP: rank %d/%d, batch per GPU %d, global batch %d",
                    rank, world, args.batch_size, args.batch_size * world)
    upstream = verify_upstream(strict=True)
    if not FK_ASSETS.is_file():
        raise FileNotFoundError(f"Missing {FK_ASSETS}; build it from your SMPL model with scripts/build_smpl_fk_assets.py")

    cfg = SixPartVAEConfig(latent_dim=args.latent_dim, width=args.width,
                           hidden_size=args.width, depth=args.depth)
    contract = LengthContract.load(args.length_contract)
    part_split = load_part_split()

    log.info("upstream commit: %s", upstream)
    log.info("model configuration: %s", asdict(cfg))
    log.info("training recipe comparison:\n%s", recipe_table(args))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model = SixPartCausalVAE(cfg, part_split).to(args.device)
    core = model                                  # the unwrapped model: EMA / checkpoints / eval / sampling noise go through it
    if world > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)
    counts = core.parameter_counts()
    log.info("parameters: total %s | per part %s", f"{counts['total']:,}",
             {k: f"{v:,}" for k, v in counts.items() if k != "total"})

    norm = None if args.no_feat_norm else load_feat141_norm(args.feat_norm, device=args.device)
    if norm is not None:
        log.info("feature normalisation: %s (sha256 %s...)", norm.path.name, norm.sha256[:16])
    else:
        log.warning("feature normalisation is off -- ablation only, the checkpoint must not be used downstream")

    fk = np.load(FK_ASSETS)
    parents = torch.from_numpy(fk["parents"])
    offsets = torch.from_numpy(fk["rest_offsets"])

    if args.dry_run:
        (args.out_dir / "dry_run.json").write_text(json.dumps(
            {"upstream": upstream, "cfg": asdict(cfg), "params": counts,
             "contract": asdict(contract), "device": args.device},
            ensure_ascii=False, indent=2))
        log.info("dry-run passed; output %s", args.out_dir / "dry_run.json")
        return 0

    store = build_store()
    tr = MotionWindowDataset("train", args.seed, contract, store=store)
    va = MotionWindowDataset("val", args.seed, contract, store=store)
    for name, ids in store.missing.items():
        if ids:
            log.warning("motion16 missing for %d %s ids (left out): %s", len(ids), name, ids[:10])
    coll = partial(collate_windows, contract=contract)
    if world > 1:
        tr_sampler = DistributedBucketBatchSampler(
            tr.lengths, contract, args.batch_size, world, rank, True, seed=args.seed)
    else:
        tr_sampler = DiscreteBucketBatchSampler(tr.lengths, contract, args.batch_size, True, seed=args.seed)
    va_sampler = DiscreteBucketBatchSampler(va.lengths, contract, args.batch_size, False, seed=args.seed)
    # when the DataLoader builds its iterator it draws a _base_seed with `torch.empty(()).random_()`, **from the global RNG**.
    # On resume this draw happens after the RNG was restored and shifts the whole random stream by one -- measured on the DiT:
    # identical data (sid) but different RNG fingerprints, and the loss diverges at the first resumed step.
    # With a private generator per loader the global RNG is consumed only by the model, so checkpoints reproduce exactly.
    # (Worker seeding also uses that private generator, but the datasets draw their random numbers with explicit
    #   default_rng(per index) and do not depend on worker seeds, so the data are unaffected.)
    g_tr = torch.Generator().manual_seed(args.seed + 1)
    g_va = torch.Generator().manual_seed(args.seed + 2)
    tr_loader = DataLoader(tr, batch_sampler=tr_sampler, collate_fn=coll, num_workers=args.num_workers,
                           generator=g_tr)
    va_loader = DataLoader(va, batch_sampler=va_sampler, collate_fn=coll,
                           num_workers=args.num_workers, generator=g_va)
    log.info("train %d samples / %d batches; val %d samples / %d batches",
             len(tr), len(tr_sampler), len(va), len(va_sampler))

    opt = torch.optim.AdamW(core.parameters(), lr=args.lr, betas=(0.9, 0.99),
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=args.milestones, gamma=args.lr_decay)
    loss_cfg = VAELossConfig(recons_loss=args.recons_loss, kl_weight=args.kl_weight,
                             kl_warmup_iter=args.kl_warmup_iter)

    history: list[dict] = []
    step, epoch, t0 = 0, 0, time.time()
    # first step of this segment: s/step after a resume must be "time of this segment / steps of this segment",
    # otherwise the numerator is this segment's time and the denominator the global step count, a fake speed-up.
    step0 = 0
    n_skipped = 0
    bie = 0            # batch_in_epoch: batches consumed in this epoch (including skipped ones)
    resume_offset = 0  # batches to skip in the first epoch after a resume
    # early stopping looks only at **val recon**. The script skips batches (non-finite values),
    # so the train loss is not a valid indicator.
    best_recon, since_improve, stop_reason = float("inf"), 0, "ran to max_steps"

    if args.resume is not None:
        # the crux of segmented training: all six pieces of state are needed; missing one means "looks resumed, actually restarted".
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        # the normalisation must match the checkpoint, otherwise data in new units continue a model in old units --
        # training runs and the loss decreases, but the model is broken. Fail closed.
        want = ck.get("feat_norm_sha256", "__absent__")
        have = None if norm is None else norm.sha256
        if want != have:
            raise ValueError(
                f"normalisation of the resume does not match: checkpoint {want}, now {have}. "
                "(`__absent__` = an old checkpoint from before normalisation; it cannot be resumed with normalised data.)")
        core.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step, epoch, n_skipped = ck["step"], ck["epoch"], ck.get("skipped", 0)
        # **the crux of resuming**: without restoring the position within the epoch, a resume restarts at batch 0,
        # feeding the previous segment's data again and skipping what it should see (measured recon difference 0.9% relative).
        bie = resume_offset = ck.get("batch_in_epoch", 0)
        step0 = ck["step"]
        if "batch_in_epoch" not in ck:
            raise KeyError(
                f"{args.resume} has no batch_in_epoch -- an old checkpoint from before this was fixed; "
                "resuming would be silently misaligned. Train from scratch, or add the key after checking manually.")
        history = ck.get("history", [])
        best_recon = ck.get("best_recon", float("inf"))
        since_improve = ck.get("since_improve", 0)
        torch.set_rng_state(ck["rng"]["torch"])
        np.random.set_state(ck["rng"]["numpy"])
        log.warning("resumed from %s: step=%d epoch=%d best_recon=%.6f since_improve=%d",
                    args.resume, step, epoch, best_recon, since_improve)
    while step < args.max_steps:
        tr.set_epoch(epoch)
        tr_sampler.set_epoch(epoch, resume_offset)
        resume_offset = 0          # applies only to the **first** epoch after a resume
        for b in tr_loader:
            bie += 1
            if step >= args.max_steps:
                break
            L = b["valid_frames"].to(args.device, non_blocking=True)
            x = normalize_batch(b["feat"].to(args.device, non_blocking=True), L, norm)
            # **core is required**: DDP only proxies nn.Module methods, not the custom methods
            # of the wrapped model (`make_generators`). model.xxx would raise AttributeError.
            g = core.make_generators(args.seed, b["sample_ids"], epoch)

            if step < args.warmup_iter:                    # linear warmup (as upstream)
                for pg in opt.param_groups:
                    pg["lr"] = args.lr * (step + 1) / (args.warmup_iter + 1)

            opt.zero_grad(set_to_none=True)
            # **must be model(...)**: DDP hooks its reducer only into forward;
            # bypassing it, gradients are not all-reduced and nothing raises (measured with two ranks: gradient difference 1.137e-02).
            out = model(x, g)
            lo = six_part_vae_loss(out.recon, x, out.mu, out.logvar, L,
                                   part_split, loss_cfg, step=step)
            # skipping a batch must be a **collective** decision: if only one rank continues, the others
            # wait forever in all-reduce -- DDP hangs.
            bad = torch.tensor([0.0 if torch.isfinite(lo.total) else 1.0], device=args.device)
            if world > 1:
                dist.all_reduce(bad, op=dist.ReduceOp.MAX)
            if bad.item() > 0:
                # skip only non-finite values, no absolute "loss > constant" threshold -- such an upstream threshold once
                # made a run spin 540 epochs without a single parameter update. Skipped batches must be counted and logged.
                n_skipped += 1
                log.warning("step %d: non-finite loss (finite on this rank=%s), skipped on all ranks (total %d)",
                            step, bool(torch.isfinite(lo.total)), n_skipped)
                opt.zero_grad(set_to_none=True)
                step += 1
                continue
            lo.total.backward()
            # when backward returns, all-reduce is done; this clips the **synchronised** gradients.
            gn = torch.nn.utils.clip_grad_norm_(core.parameters(), args.grad_clip)
            opt.step()
            if step >= args.warmup_iter:
                sched.step()
            step += 1

            if step % args.log_every == 0 or step == args.max_steps:
                log.info("step %6d/%d | updates=%d skip_rate=%.4f | loss %.5f recon %.5f "
                         "kl %.5f | grad %.3f lr %.2e | %.2f s/step",
                         step, args.max_steps, step - n_skipped, n_skipped / max(step, 1),
                         float(lo.total), float(lo.recon), float(lo.kl), float(gn),
                         opt.param_groups[0]["lr"], (time.time() - t0) / max(step - step0, 1))
                if str(args.device).startswith("cuda"):
                    log.info("       peak memory reserved %.2f GiB / alloc %.2f GiB (this rank)",
                             torch.cuda.max_memory_reserved(args.device) / 2 ** 30,
                             torch.cuda.max_memory_allocated(args.device) / 2 ** 30)
            if step % args.eval_every == 0 or step == args.max_steps:
                # only the main process evaluates and writes; the other ranks wait at the barrier below.
                # eval goes through core, not the DDP wrapper -- DDP.forward on one rank only would corrupt the reducer state.
                ev = (evaluate(core, va_loader, args.eval_batches, part_split,
                               parents, offsets, args.device, loss_cfg, norm)
                      if is_main else None)
                if is_main:
                    ev.update({"step": step, "elapsed_s": time.time() - t0,
                               "updates": step - n_skipped, "skipped": n_skipped})
                    history.append(ev)
                    log.info("[eval] step %d | recon %.5f | geodesic %.3f deg | MPJPE %.2f mm | "
                             "root drift %.2f mm | latent std ratio %.2f",
                             step, ev["recon"], ev["geo_mean_deg"],
                             ev["fk_mpjpe_m_mean"] * 1000, ev["root_final_drift_m_mean"] * 1000,
                             ev["latent_stats"]["_summary"]["std_ratio_max_over_min"])
                    # the first eval must count as an improvement: best_recon starts at inf,
                    # (inf - x)/inf = nan, and nan > delta is always False, which would waste one patience step.
                    improved = (best_recon == float("inf") or
                                (best_recon - ev["recon"]) / best_recon > args.early_stop_min_delta)
                    if improved:
                        best_recon, since_improve = ev["recon"], 0
                    else:
                        since_improve += 1
                    ev["best_recon"], ev["evals_since_improve"] = best_recon, since_improve
                    (args.out_dir / "history.json").write_text(
                        json.dumps(history, ensure_ascii=False, indent=2))
                    # save core, not the DDP wrapper, otherwise the keys get an extra `module.` prefix
                    # and single-GPU resumes or the DiT loading would not match.
                    torch.save({"model": core.state_dict(), "opt": opt.state_dict(),
                                "sched": sched.state_dict(), "step": step, "epoch": epoch,
                                "skipped": n_skipped, "history": history,
                                "batch_in_epoch": bie,
                                "best_recon": best_recon, "since_improve": since_improve,
                                "cfg": asdict(cfg),
                                "args": vars(args) | {"out_dir": str(args.out_dir),
                                                      "resume": str(args.resume)},
                                "upstream_commit": upstream, "missing_motion16": store.missing,
                                "feat_norm_sha256": None if norm is None else norm.sha256,
                                "rng": {"torch": torch.get_rng_state(),
                                        "numpy": np.random.get_state()}},
                               args.out_dir / "last.pt")
                    if improved:
                        torch.save({"model": core.state_dict(), "step": step,
                                    "cfg": asdict(cfg), "recon": ev["recon"],
                                    "feat_norm_sha256": None if norm is None else norm.sha256,
                                    "upstream_commit": upstream}, args.out_dir / "best.pt")

                # early stopping must be a **collective** decision, broadcast: only rank 0 sees val recon;
                # if it broke alone while the other ranks continued, they would hang in all-reduce.
                stop_flag = torch.tensor(
                    [1.0 if (is_main and args.early_stop_patience > 0
                             and since_improve >= args.early_stop_patience) else 0.0],
                    device=args.device)
                if world > 1:
                    dist.broadcast(stop_flag, src=0)
                    dist.barrier()
                if stop_flag.item() > 0:
                    stop_reason = (f"early stop: val recon did not improve relatively by more than "
                                   f"{args.early_stop_min_delta:g} in {since_improve} consecutive evals"
                                   f" (best={best_recon:.6f})")
                    log.warning("[early-stop] %s", stop_reason)
                    break
        else:
            epoch += 1
            bie = 0
            continue
        break

    if world > 1:
        dist.barrier()
    if not is_main:
        dist.destroy_process_group()
        return 0
    summary = {"upstream_commit": upstream, "cfg": asdict(cfg), "params": counts,
               "args": vars(args) | {"out_dir": str(args.out_dir)},
               "final": history[-1] if history else None, "history": history,
               "wall_clock_s": time.time() - t0, "skipped_batches": n_skipped,
               "steps": step, "stop_reason": stop_reason, "best_recon": best_recon,
               "missing_motion16": store.missing, "world_size": world,
               "global_batch": args.batch_size * world}
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    log.info("done: %d steps, %.1f minutes, output %s", step, (time.time() - t0) / 60, args.out_dir)
    if world > 1:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
