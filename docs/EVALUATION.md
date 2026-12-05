# Generation and evaluation

The paper evaluates every paired backbone on the HumanML3D test split with 20 generation seeds (0-19); each table entry
is the mean and sample standard deviation over the seeds of the per-seed result.

## 1. Generation

Every generation run is a two-step `prepare` / `run`: `prepare` fixes the caption pool, the batch layout, the per-batch
seeds and the checkpoint (sha256 recorded) in `<run>/plan.json`; `run` writes `<run>/<arm>/bank.npz` (141-D at the
original scale, requested lengths capped at 300 frames). Two banks of a pair are comparable item by item only if they
come from plans with the same caption pool, layout and seed; the evaluation checks this.

    S=0   # generation seed, 0..19
    # part-latent: both arms from one plan
    python scripts/generate_part_latent.py prepare --run gen/part_latent_s$S --seed $S \
        --b0-checkpoint runs/part_latent/best_ema.pt \
        --e1-checkpoint checkpoints/generators/part_latent_eventweaver.pt
    python scripts/generate_part_latent.py run --plan gen/part_latent_s$S/plan.json --arm b0
    python scripts/generate_part_latent.py run --plan gen/part_latent_s$S/plan.json --arm e1

    # CMDM: one plan per arm (same pool, layout and seed)
    python scripts/generate_cmdm.py prepare --run gen/cmdm_s$S --cmdm-run runs/cmdm --seed $S
    python scripts/generate_cmdm.py run --plan gen/cmdm_s$S/plan.json
    python scripts/generate_cmdm_event.py prepare --run gen/cmdm_event_s$S --cmdm-run checkpoints/generators/cmdm_eventweaver.pt --seed $S
    python scripts/generate_cmdm_event.py run --plan gen/cmdm_event_s$S/plan.json

    # MotionLab: the +EventWeaver plan is derived from the caption-only plan
    python scripts/generate_motionlab.py prepare --run gen/motionlab_s$S --checkpoint runs/motionlab --seed $S
    python scripts/generate_motionlab.py run --plan gen/motionlab_s$S/plan.json
    python scripts/generate_motionlab_event.py prepare --run gen/motionlab_event_s$S \
        --ml-run checkpoints/generators/motionlab_eventweaver.pt --pair-plan gen/motionlab_s$S/plan.json --seed $S
    python scripts/generate_motionlab_event.py run --plan gen/motionlab_event_s$S/plan.json

`--cmdm-run`, `--checkpoint` and `--ml-run` accept either a single checkpoint file or a finished training run directory
(selection rule in `docs/TRAINING.md`). Sampling uses each backbone's upstream defaults: classifier-free guidance 3.0
and 50 steps for CMDM and the part-latent backbone, guidance 2.5 and 50 steps for MotionLab. `run` exits with 75 when
the optional time budget `TB_DEADLINE_EPOCH` (Unix time) would be exceeded by the next batch; rerunning continues.

**Caption-only timelines (planner).** The event condition is replaced by the planner's time plan; everything else is the
same as the reference-plan run:

    python scripts/generate_caption_only_event.py derive --src gen/cmdm_event_s$S --out gen/cmdm_event_planned_s$S \
        --event-plan runs/planner_eval/plans/test_seed$S.jsonl
    python scripts/generate_caption_only_event.py run --plan gen/cmdm_event_planned_s$S/plan.json

## 2. Scoring

One generation seed, one pair (CPU; about 30 minutes on 32 cores in our runs):

    python scripts/evaluate.py compare --arm CMDM=gen/cmdm_s$S/cmdm/bank.npz \
        --arm CMDM_Event=gen/cmdm_event_s$S/cmdm_event/bank.npz --pair CMDM_Event-CMDM --out-dir eval/cmdm_s$S

`compare` runs every evaluator in a fresh process and records a receipt per stage (finished stages are skipped when
rerun with the same command):

| Stage | Module | Measures |
|---|---|---|
| whole-sequence TMR | `eventweaver.evaluation.sequence_tmr`, `paired_sequence` | text-motion retrieval, MMDist, diversity, FID against the test motions |
| action presence | `eventweaver.evaluation.eventjudge` (`--level seq`) | per-verb Judge detection on the reliable heads |
| event clips | `eventweaver.evaluation.export_events` | cuts each event window out of the generated sequence (crop, then convert) |
| event-level TMR | `eventweaver.evaluation.event_tmr.eval_generated` | event retrieval and attribute-sensitive pairs, two evaluator seeds |
| kinematic direction | `eventweaver.evaluation.direction.run` | agreement of the motion's direction with the event's direction slot |

Twenty seeds of one pair:

    python scripts/evaluate.py aggregate --pair CMDM_Event-CMDM --runs eval/cmdm_s{0..19} --out cmdm_20seeds.json

reports, per metric, mean / sample standard deviation over seeds, the paired difference, and how many seeds have a 95%
paired bootstrap interval excluding zero (for event-level metrics both evaluator seeds must exclude zero on the same
side).

## 3. Conventions

- **Retrieval** is computed in batches of 64 (gallery 64): the items are shuffled, split into non-overlapping batches
  of 64, each item used once, and the incomplete last batch dropped; R@k is averaged over batches and repetitions.
  Metric names carry the gallery size (`t2m_R01_g64`). R@k values from different gallery sizes are not comparable.
- **Judge-based metrics** use the Judge only as a per-verb binary detector (pooled score >= 0.5). The Judge model and
  its loading code come from your EventGeter checkout (`eventweaver/eventgeter_bridge.py`, `docs/DATA.md`); the weights
  are `checkpoints/extraction/` (`docs/CHECKPOINTS.md`). Only heads that pass
  the reliability tables shipped with the evaluator (`reliability_table_{seq,window}_v1.json`; on validation, success
  > 0.75 and false-positive rate <= 0.25) are scored.
- **141-D features** in banks are raw (not normalised); every evaluator applies its own normaliser.
- Ground-truth event windows and text heads for scoring are frozen in `evaluation_inputs/` of the data root.

## 4. Reproducibility notes

- **Event-level evaluators.** The released evaluators (`evaluators/event_tmr/side_dirlr_seed{0,1}_best.ckpt`) were
  trained on the event clip library before clips outside their caption's interval were excluded. The released
  annotations list those clips in `excluded.jsonl`: train 2,474 + mirror_train 2,477, val 608, test 580. Scoring with
  the released evaluators is unaffected; retraining them from this release uses 87,944 instead of 92,895 training clips
  and 8,319 instead of 8,927 validation clips.
- **Text embeddings across machines.** Rebuilding the event-level text cache on a different CPU changed token vectors
  by up to 2.6e-5 and sentence vectors by up to 4.2e-7; of 1,432 event-level metrics, 1,362 were bitwise equal and the
  largest difference was 6.0e-9.
- **Equivalence with the paper's code.** Every evaluator in this repository was checked against the code that produced
  the paper's numbers, on the paper's banks, with the same inputs: scores, summaries and paired comparisons are equal
  value by value.
