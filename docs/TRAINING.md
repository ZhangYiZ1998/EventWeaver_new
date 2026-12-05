# Training

Commands below use the paper's settings; arguments not shown keep their defaults, which are the paper's values unless
stated otherwise. The generator trainers take `--out-dir` (a new directory), write `run_meta.json`, and resume with
`--resume <out-dir>/last.pt` (the trainer checks that the code fingerprint is unchanged); a training budget can be split
into several jobs with `--stop-after-seconds`.

Set `PYTHONHASHSEED=0` for every training run. Some data pipelines build sets of strings, whose iteration order depends
on Python's per-process hash seed; with a fixed seed two runs are reproducible value by value.

## 1. Generators (paired backbones)

Each backbone has a caption-only and a +EventWeaver trainer. Within a pair the two runs use the same data, seed, batch
layout and optimiser; the +EventWeaver run adds the event condition (temporal-part alignment, Eq. 4, and input fusion,
Eq. 5). The paper trains all six for 100,000 updates with seed 0 on whole sequences (`--unit fullseq`).

**Part-latent backbone** (frozen six-part VAE `generators/part_vae.pt`, `docs/CHECKPOINTS.md`):

    python -m eventweaver.backbones.part_latent.train --unit fullseq --max-steps 100000 --out-dir runs/part_latent
    python -m eventweaver.backbones.part_latent.event_fusion.train --unit fullseq --max-steps 100000 \
        --ema-snapshots-from 2000 --out-dir runs/part_latent_eventweaver

**CMDM** (vendored CMDM DiT, `eventweaver/_vendor/cmdm`; the same frozen VAE; schedule of the upstream
`train_ae_dit.py`: batch 64, AdamW betas (0.9, 0.99), lr 2e-4, step decay at 50,000):

    python -m eventweaver.backbones.cmdm.train --max-steps 100000 --out-dir runs/cmdm
    python -m eventweaver.backbones.cmdm.event_fusion.train --max-steps 100000 --out-dir runs/cmdm_eventweaver

**MotionLab** (frame-level; fetch and patch the upstream code first):

    bash scripts/fetch_motionlab.sh          # clones MotionLab at a pinned commit and applies third_party/motionlab/*.patch
    python -m eventweaver.backbones.motionlab.train --unit fullseq --max-steps 100000 --out-dir runs/motionlab
    python -m eventweaver.backbones.motionlab.event_fusion.train --unit fullseq --max-steps 100000 \
        --micro-batch-size 64 --out-dir runs/motionlab_eventweaver

`--micro-batch-size` only splits the batch of 128 for memory (the caption-only MotionLab run used 32).

**Checkpoint selection.** The paper generates from `best_ema.pt` (lowest EMA validation loss) of the part-latent and
MotionLab runs. For CMDM, given a run directory, generation takes whichever of `best_raw.pt` / `best_ema.pt` has the
lower recorded validation loss (`best_ema.pt` for both paper runs). The released +EventWeaver weights are these files.

## 2. Six-part VAE (optional)

The released `part_vae.pt` was trained on a motion corpus that is not part of this release (`docs/CHECKPOINTS.md`).
`eventweaver/latent/train_vae.py` trains the same model with the same recipe on HumanML3D motion16:

    python scripts/build_smpl_fk_assets.py    # once, from your SMPL model
    python -m eventweaver.latent.train_vae --out-dir runs/vae_humanml3d --latent-dim 32 --max-steps 20000

It reads train / val windows from HumanML3D (training mirrors included; one mirrored id, `M011109`, has no motion16 file
in our copy and is reported as missing). Multi-GPU training uses `torchrun`. A VAE trained this way is a HumanML3D
variant; generators trained on top of it are not the paper's models.

## 3. Event span planner (caption-only timelines)

    python -m eventweaver.planner.train --out-dir runs/planner

Trains on the training split, selects by validation NLL and writes the test time plans of the 20 generation seeds
(`plans/test_seed{0..19}.jsonl`). The released `planner/event_span_planner.pt` is the best epoch (10) of a run that was
stopped by hand after epochs 11-19 brought no validation improvement. To write the plans from the released weights:

    python -m eventweaver.planner.train --phase eval --checkpoint checkpoints/planner/event_span_planner.pt --out-dir runs/planner_eval

## 4. Judge and event extraction (EventGeter)

The Judge and the event extraction are part of [EventGeter](https://github.com/ZhangYiZ1998/EventGeter): its
`docs/TRAINING.md` gives the three-step Judge training chain whose result is the released
`extraction/J141V3_dir_s0_consolidated.ckpt`, and its `docs/EXTRACTION.md` the extraction (Section 4.2). The released
annotations are the output of that pipeline on HumanML3D, so training and evaluation here do not need to rerun it.
The assembled data root already contains the Judge training labels (`judge_train/`, `splits/`); to train the Judge
from it, run EventGeter's commands with `EVENTGETER_DATA_ROOT=$EVENTWEAVER_DATA_ROOT` and
`EVENTGETER_MOTION16=$EVENTWEAVER_MOTION16`.

## 5. Evaluators (optional; the frozen evaluators are released)

**Whole-sequence TMR** (official TMR recipe, HumanML3D whole sequences):

    python -m eventweaver.evaluation.sequence_tmr_texts --out sequence_tmr_texts.txt
    python scripts/build_text_cache.py --texts-file sequence_tmr_texts.txt --batch-size 1 --max-len 256 \
        --out-dir $EVENTWEAVER_DATA_ROOT/inputs/sequence_tmr_text_cache
    python -m eventweaver.evaluation.sequence_tmr_train --text-cache $EVENTWEAVER_DATA_ROOT/inputs/sequence_tmr_text_cache \
        --out-dir runs/sequence_tmr --accelerator gpu

**Event-level TMR** (TMR plus the slot loss, arm `side_dirlr`, seeds 0 and 1):

    python scripts/build_event_tmr_negatives.py --annotations <annotation package>
    python -m eventweaver.evaluation.event_tmr.texts --split train mirror_train val \
        --negatives $EVENTWEAVER_DATA_ROOT/inputs/event_tmr_negatives --out event_train_texts.txt
    python scripts/build_text_cache.py --texts-file event_train_texts.txt --batch-size 1 --max-len 256 \
        --out-dir $EVENTWEAVER_DATA_ROOT/inputs/event_tmr_train_text_cache
    python -m eventweaver.evaluation.event_tmr.train --arm side_dirlr --slot-tau-mode learnable --seed 0 \
        --text-cache $EVENTWEAVER_DATA_ROOT/inputs/event_tmr_train_text_cache --epochs 100 --batch-size 32 \
        --max-frames 300 --accelerator gpu --out-dir runs/event_tmr_side_dirlr_seed0

The released event-level evaluators were trained on a clip library that still contained the clips the annotations
now list as excluded (`docs/EVALUATION.md`), so retraining from this release uses about 5% fewer training clips.
