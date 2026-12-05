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

## Setup

    conda env create -f environment.yml && conda activate eventweaver
    export PYTHONPATH=$PWD PYTHONHASHSEED=0
    git clone https://github.com/ZhangYiZ1998/EventGeter third_party_src/EventGeter
    bash scripts/fetch_motionlab.sh                 # only for the MotionLab backbone

Then:

1. **Data** - build motion16 and parse the captions with EventGeter, then assemble the data root from the released
   text-free annotations: [`docs/DATA.md`](docs/DATA.md).
2. **Checkpoints** - download the released weights into `checkpoints/`: [`docs/CHECKPOINTS.md`](docs/CHECKPOINTS.md).
3. **Generate and evaluate** - [`docs/EVALUATION.md`](docs/EVALUATION.md); **train** - [`docs/TRAINING.md`](docs/TRAINING.md).

[`docs/REPRODUCE.md`](docs/REPRODUCE.md) maps each experiment of the paper to its commands.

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
