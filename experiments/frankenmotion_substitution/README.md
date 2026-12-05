# FrankenMotion annotation substitution

Paper Section 5b / Appendix I. The FrankenMotion part-level generator is trained three times on the FrankenStein data
and differs only in its local (per-body-part) labels:

| arm | local labels |
|---|---|
| F | the official FrankenMotion part-level annotations |
| E | EventWeaver events extracted by a Judge trained from scratch on FrankenStein, projected onto FrankenMotion's eight local channels |
| C | none (local-text inputs fixed to 0; caption only) |

The FrankenMotion source is used **unmodified**. Every change (141-D motion at 30 fps, one shared normalisation for
all arms, a loss averaged over valid elements, the caption-only switch) is passed as configuration overrides or as
subclasses (`fm_loss.py`, `fm_text.py`, `fm_callbacks.py`).

No trained weights of this experiment are distributed (the FrankenStein Judge, the three generators, the shared
normalisation and the rulers): every one of them is trained from scratch with the steps below.

## License

This directory wraps FrankenMotion and is distributed under **FrankenMotion's license: non-commercial research,
education and artistic use only** (`LICENSE` in this directory). The rest of the repository is MIT-licensed. If you use
it, please cite FrankenMotion (Li et al., *FrankenMotion: Part-level Human Motion Generation and Composition*,
arXiv:2601.10909).

## Requirements

- FrankenMotion at commit `6ea7d9d5b9b1b76eb0cda74fa78450d5d531d63b`: `bash scripts/fetch_frankenmotion.sh`. Create its
  conda environment from its `environment.yml` (the *FrankenMotion env* below).
- The FrankenStein dataset (annotations and splits) from the FrankenMotion release, AMASS (SMPL+H G), and the body
  models described in `docs/DATA.md`.
- Environment variables (defaults under `third_party_src/` and `datasets/`):
  `EVENTWEAVER_FRANKENMOTION_ROOT`, `EVENTWEAVER_FRANKENSTEIN`, `EVENTWEAVER_AMASS`, and `EVENTWEAVER_FM_WORK` (all
  outputs of this experiment).
- An EventGeter checkout (`docs/DATA.md`) for step 3; set its `EVENTGETER_FM_WORK` to the same directory as
  `EVENTWEAVER_FM_WORK`.

Prefix: `M=experiments.frankenmotion_substitution`. Unless noted, steps run in the EventWeaver environment.

## Steps

1. **Motion**: FrankenStein to 141-D features at 30 fps (crop, then convert; no sample is removed).

       python -m $M.build_141d

2. **F labels**: label adapter in the layout of the official `annotations.json` *(FrankenMotion env)*.

       python -m $M.label_adapter --labels frankenmotion

3. **E labels**: train the Judge on the FrankenStein train split and extract events in EventGeter, then project the
   events onto the eight channels here.

       # in the EventGeter checkout: examples/frankenstein/README.md (Judge inputs, parse, configuration, vocabulary,
       # normalisation, direction frames, Judge training, extraction) -> ev_{train,val,test}.jsonl, parser_export.jsonl
       cat ev_train.jsonl ev_val.jsonl ev_test.jsonl > EV.jsonl
       python -m $M.labels --events EV.jsonl --export $EVENTWEAVER_FM_WORK/judge_inputs/parser_export.jsonl \
           --out labels.json                                                                 # (FrankenMotion env)
       python -m $M.label_adapter --labels eventweaver --compiled labels.json                # (FrankenMotion env)

   Events overlapping on one channel at the same time are composed by one generic rule (`overlap_compose.py`).

4. **Shared normalisation** for all arms: one text PCA fitted on the train texts of both label sources, plus motion and
   text statistics *(FrankenMotion env; `text_cache embed` needs a GPU)*.

       python -m $M.text_cache list  --adapter ADAPTERS/eventweaver --out-dir TEXT_CACHE
       python -m $M.text_cache embed --out-dir TEXT_CACHE
       python -m $M.text_cache merge --out-dir TEXT_CACHE --check-adapter ADAPTERS/frankenmotion --check-adapter ADAPTERS/eventweaver
       python -m $M.pca_texts --source frankenmotion=ADAPTERS/frankenmotion --source eventweaver=ADAPTERS/eventweaver --out pca_texts.json
       python -m $M.shared_norm --text-cache TEXT_CACHE --pca-texts pca_texts.json ...

5. **Train** the three arms (1000 epochs, batch 64, seed 1234; resumable with `--resume`) *(FrankenMotion env, GPU)*.

       python -m $M.train --labels frankenmotion --run-dir runs/F --shared-norm SN --shared-norm-sha256 SHA
       python -m $M.train --labels eventweaver   --run-dir runs/E --shared-norm SN --shared-norm-sha256 SHA
       python -m $M.train --labels frankenmotion --zero-local --run-dir runs/C --shared-norm SN --shared-norm-sha256 SHA

6. **Generate** the test split. Each model is sampled with the requests of its own label arm. All arms share the
   caption pool and the per-batch seeds (paper: seeds 0..5) *(FrankenMotion env)*.

       python -m $M.generate --run-dir runs/F --out-dir gen/F_s0 --seed 0

7. **Rulers** (`rulers/`): three retrieval evaluators trained from scratch on FrankenStein. One works on F event
   clips, one on E event clips, one on whole sequences. Every bank is scored by all three, and comparisons are made
   only within one ruler.

       python -m $M.rulers.smpl_cache
       python -m $M.rulers.event_clips --labels frankenmotion      # and --labels eventweaver
       python -m $M.rulers.seq_lib
       python -m $M.rulers.normalizer --shared-norm SN
       python -m $M.rulers.texts --out texts.txt
       python scripts/build_text_cache.py --texts-file texts.txt --batch-size 1 --max-len 256 --out-dir RULERS/text_cache
       python -m $M.rulers.train --ruler frankenmotion --out-dir rulers/F_s0 --seed 0          # seeds 0, 1; F / E / S
       python -m $M.rulers.qualify --ruler frankenmotion --ckpt s0=rulers/F_s0/checkpoints/best.ckpt ...
       python -m $M.rulers.evaluate --ruler frankenmotion --ckpt s1=rulers/F_s1/checkpoints/best.ckpt \
           --bank F_s0=gen/F_s0 --bank E_s0=gen/E_s0 --bank C_s0=gen/C_s0 ... --pair E-F --pair C-F --out scores_F.json

## Provenance

Each step was checked against the research code that produced the paper's numbers:

- Steps 1–5 and 7 (CPU; seeded steps on short runs): equal bitwise, run with the same inputs in the same job.
  - This covers the motion features, the label adapters, the projected labels, the PCA text list, the text cache, and
    the shared normalisation. The Judge steps of step 3 (inputs, configuration, lines, vocabulary, normalisation,
    direction marks, Judge training, extraction) are checked in EventGeter (`examples/frankenstein/README.md`).
  - It also covers the training configuration after the declared renames, short training runs of all three arms
    including resume, and the ruler libraries and ruler training.
- Step 6: generation of all three arms from the paper checkpoints is equal bitwise.
- Ruler qualification and scoring: on the paper ruler checkpoints and the 18 paper banks, they reproduce the stored
  results exactly.
- Shared normalisation: the stored artifact itself was built on another machine. Its randomized-SVD PCA differs from
  any rerun by up to 1.4e-4, and the research script shows exactly the same difference.
