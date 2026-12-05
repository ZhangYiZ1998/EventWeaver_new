# EventWeaver: Automatic Event Supervision for Controllable Motion Generation

Code to reproduce the paper. EventWeaver recovers event-level supervision (what happens, when, and with which body
parts) from ordinary caption-motion pairs: a semantic parser splits each caption into events, a per-verb Judge locates
them in the motion, and the resulting events condition text-to-motion generators through temporal-part alignment and
input fusion.

The event extraction (parser, Judge, extraction) is maintained separately at
[EventGeter](https://github.com/ZhangYiZ1998/EventGeter); it turns a long-sequence dataset into an event dataset. This
repository holds everything that uses the events: the generators, their evaluation and the experiments of the paper.
It loads EventGeter from a local checkout for the Judge-based evaluation.

| Part | Code |
|---|---|
| Motion representation (141-D), cropping and conversion | `eventweaver/motion`, `eventweaver/data` |
| Data assembly from the released text-free annotations | `scripts/prepare_data.py`, `eventweaver/data` |
| Event conditioning (temporal-part alignment, input fusion) | `eventweaver/fusion` |
| Three paired backbones, caption-only and +EventWeaver: part-latent, CMDM, MotionLab | `eventweaver/backbones`, `eventweaver/latent` |
| Caption-only event span planner | `eventweaver/planner` |
| Evaluation: whole-sequence TMR, event-level TMR, Judge action presence, kinematic direction, paired bootstrap | `eventweaver/evaluation`, `scripts/evaluate.py` |
| Routing ablation, subgroup analysis, FrankenMotion annotation substitution, human-study scoring | `experiments/` |

The parser in EventGeter keeps being improved, so events rebuilt with its current version can differ slightly from the
released annotations (about 1.5% of the events of the training sequences do not align; `docs/DATA.md` explains how
this is handled).

## Reproducing the paper

Every command runs from the repository root. The documents linked in each step give the options and the checks.

**1. Environment**

    conda env create -f environment.yml && conda activate eventweaver
    export PYTHONPATH=$PWD PYTHONHASHSEED=0
    git clone https://github.com/ZhangYiZ1998/EventGeter third_party_src/EventGeter
    bash scripts/fetch_motionlab.sh                 # only for the MotionLab backbone

**2. Weights and annotations** (the `v1.0` releases; sizes and sha256 in [`docs/CHECKPOINTS.md`](docs/CHECKPOINTS.md))

    U=https://github.com/ZhangYiZ1998
    mkdir -p checkpoints
    for f in EventGeter/releases/download/v1.0/eventgeter_extraction_v1.tar \
             EventWeaver_new/releases/download/v1.0/eventweaver_{generators,planner,evaluators}_v1.tar; do
        curl -LO "$U/$f" && tar -xf "$(basename "$f")" -C checkpoints
    done
    curl -LO $U/EventWeaver_new/releases/download/v1.0/eventweaver_annotations_v1.tar.gz
    tar -xzf eventweaver_annotations_v1.tar.gz       # -> annotations_v1/ (text-free)

**3. Data** from your HumanML3D copy (including `texts/`) and the SMPL model ([`docs/DATA.md`](docs/DATA.md)).
motion18 comes from the official HumanML3D preprocessing (EventGeter's `docs/DATA.md`, section 1).

    G=third_party_src/EventGeter
    python $G/scripts/build_motion16.py --src datasets/HumanML3D/motion18 --out datasets/HumanML3D/motion16
    python $G/scripts/parse_texts.py --texts-dir datasets/HumanML3D/texts \
        --output datasets/eventweaver/inputs/text_events/events.jsonl
    python scripts/prepare_data.py assemble --annotations annotations_v1 --texts datasets/HumanML3D/texts \
        --text-events datasets/eventweaver/inputs/text_events/events.jsonl --out datasets/eventweaver
    python scripts/build_text_cache.py --texts-file datasets/eventweaver/inputs/long_text_cache/texts.txt \
        --skip-sent --batch-size 1 --workers 32 --threads-per-worker 1 --max-len 256 \
        --out-dir datasets/eventweaver/inputs/long_text_cache
    python -m eventweaver.evaluation.event_tmr.texts --split val test --out event_texts.txt
    python scripts/build_text_cache.py --texts-file event_texts.txt --batch-size 1 --max-len 256 \
        --out-dir datasets/eventweaver/inputs/event_tmr_text_cache

**4. Caption-only generators** for the paired comparisons ([`docs/TRAINING.md`](docs/TRAINING.md), section 1):

    python -m eventweaver.backbones.part_latent.train --unit fullseq --max-steps 100000 --out-dir runs/part_latent
    python -m eventweaver.backbones.cmdm.train --max-steps 100000 --out-dir runs/cmdm
    python -m eventweaver.backbones.motionlab.train --unit fullseq --max-steps 100000 --out-dir runs/motionlab

**5. Generate and evaluate** one generation seed of one pair, here CMDM ([`docs/EVALUATION.md`](docs/EVALUATION.md)
has the part-latent and MotionLab pairs):

    S=0      # the paper uses seeds 0..19
    python scripts/generate_cmdm.py prepare --run gen/cmdm_s$S --cmdm-run runs/cmdm --seed $S
    python scripts/generate_cmdm.py run --plan gen/cmdm_s$S/plan.json
    python scripts/generate_cmdm_event.py prepare --run gen/cmdm_event_s$S \
        --cmdm-run checkpoints/generators/cmdm_eventweaver.pt --seed $S
    python scripts/generate_cmdm_event.py run --plan gen/cmdm_event_s$S/plan.json
    python scripts/evaluate.py compare --arm CMDM=gen/cmdm_s$S/cmdm/bank.npz \
        --arm CMDM_Event=gen/cmdm_event_s$S/cmdm_event/bank.npz --pair CMDM_Event-CMDM --out-dir eval/cmdm_s$S

After all 20 seeds:

    python scripts/evaluate.py aggregate --pair CMDM_Event-CMDM --runs eval/cmdm_s{0..19} --out cmdm_20seeds.json

The other experiments of the paper (caption-only timelines, the event-level evaluator, ablations, subgroups,
FrankenMotion substitution, human studies) are listed with their commands in [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

## What is and is not released

- **Released:** all code above; text-free annotations (event windows, body parts, slot values, splits, evaluation
  inputs, Judge training labels); the +EventWeaver weights of the three backbones; the Judge, the six-part VAE, the
  planner and the frozen evaluators.
- **Not released:** HumanML3D captions or any text derived from them (restored locally from your copy); AMASS and SMPL
  files; caption-only generator weights (train them with the same entry points); the human-study rating data. The
  six-part VAE was trained on a larger motion corpus that is not part of this release; `eventweaver/latent/train_vae.py`
  trains the same model on HumanML3D instead.

## License

MIT (`LICENSE`), except `experiments/frankenmotion_substitution/` (FrankenMotion's non-commercial license) and the
vendored third-party code listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
