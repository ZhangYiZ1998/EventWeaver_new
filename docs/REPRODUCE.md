# Reproducing the paper

Prerequisites: data root (`docs/DATA.md`) and checkpoints (`docs/CHECKPOINTS.md`). Every experiment below runs from the
repository root with `PYTHONPATH=$PWD PYTHONHASHSEED=0`.

| Paper | What to run | Details |
|---|---|---|
| Event extraction and the event set (Sections 4.1-4.3, Appendix A) | [EventGeter](https://github.com/ZhangYiZ1998/EventGeter) with the released Judge; the released annotations are its output | EventGeter's `docs/EXTRACTION.md`, `docs/TRAINING.md` |
| Event-supervision gain on HumanML3D (three paired backbones, 20 generation seeds) | train or download, `scripts/generate_*.py` for seeds 0-19, `scripts/evaluate.py compare` per seed, `aggregate` over seeds | `docs/TRAINING.md` section 1, `docs/EVALUATION.md` |
| Caption-only timelines (planner) | `eventweaver.planner.train`, `scripts/generate_caption_only_event.py`, then the same evaluation | `docs/TRAINING.md` section 3, `docs/EVALUATION.md` |
| Event-level evaluator (Section 5a, Appendix H) | `eventweaver.evaluation.event_tmr.train`, `eval_generated` | `docs/TRAINING.md` section 5 |
| Ablation: event content and explicit routing | `experiments/routing_ablation` | its `README.md` |
| Subgroup analysis | `experiments/subgroups` | its `README.md` |
| FrankenMotion annotation substitution (Section 5b, Appendix I) | `experiments/frankenmotion_substitution`; its Judge and extraction steps are EventGeter's `examples/frankenstein` | its `README.md` |
| Held-out parser check (appendix) | EventGeter's `experiments/parser_heldout` (the reference annotation is not distributed); tables by `experiments/human_study/make_tables.py` | its `README.md` |
| Human studies (appendix) | `experiments/human_study` (scoring only; the rating data is not distributed) | its `README.md` |

## How this release was checked

Each component was migrated from the code that produced the paper's numbers and compared with it on the same inputs
and seeds, with a control that must differ:

- **Equal value by value** with the paper's code: generation of all six arms (first batch of a generation seed; generated features, latents and seeds) and two training
  steps of every trainer, the planner (its 21 time plans equal the paper's files byte for byte), the six-part VAE
  trainer, both TMR evaluator trainings (short CPU
  runs), Judge, direction and event-level TMR scoring on the paper's banks, the 20-seed aggregation, the routing
  ablation, the subgroup analysis, the FrankenMotion substitution (data, label projection, training, generation, evaluators) and
  the human-study scoring. The extraction, the Judge training chain and the parser check are checked in EventGeter.
- **Data:** with the paper's parser output, `scripts/prepare_data.py assemble` reproduces the paper's data root file
  by file, and the generator text cache is rebuilt byte for byte.
- **Not re-run:** full 100,000-update trainings and full 20-seed generation (the comparisons above cover the code
  paths, not the compute). Floating-point results that depend on the CPU (text embeddings, randomised SVD in the
  FrankenMotion experiment) were compared against a rerun of the paper's code on the same machine; their differences
  to the archived files are listed in the respective documents.
