# Data

EventWeaver trains and evaluates on HumanML3D. HumanML3D captions and AMASS motions cannot be redistributed, so this
repository ships **text-free annotations** and the scripts that rebuild everything else from your own copies.

| You provide | Where it goes (default; environment variable) |
|---|---|
| HumanML3D (official preprocessing output and `texts/`) | `datasets/HumanML3D/` |
| SMPL neutral body model ([smpl.is.tue.mpg.de](https://smpl.is.tue.mpg.de)) | `datasets/smpl/smpl/SMPL_NEUTRAL.pkl` (`EVENTWEAVER_SMPL_DIR`, or the file itself via `EVENTWEAVER_SMPL_MODEL`) |
| A checkout of [EventGeter](https://github.com/ZhangYiZ1998/EventGeter) (parser, Judge, extraction) | `third_party_src/EventGeter` (`EVENTWEAVER_EVENTGETER_ROOT`) |
| The released annotation package ([`eventweaver_annotations_v1.tar.gz`](https://github.com/ZhangYiZ1998/EventWeaver_new/releases/download/v1.0/eventweaver_annotations_v1.tar.gz) of the `v1.0` release, 12,722,428 bytes, sha256 `eba95ba575427c3dd7277f398b7c0859428fea94e690e696be7e11a6dbe343a6`; unpacks to `annotations_v1/`) | anywhere; passed to `scripts/prepare_data.py --annotations` |

| Built here | Default location (environment variable) |
|---|---|
| motion16 arrays (with EventGeter) | `datasets/HumanML3D/motion16` (`EVENTWEAVER_MOTION16`) |
| data root (sequences, event clips, 141-D features, text caches, evaluation inputs, splits, Judge training labels) | `datasets/eventweaver` (`EVENTWEAVER_DATA_ROOT`) |

All motion is 30 fps, Y up. The 141-D feature of the paper (Eq. 3) is computed from motion16 by
`motion16_to_141d` (`eventweaver/motion/feat141.py`, the same file as EventGeter's `eventgeter/judge/feat141.py`);
windows are always **cropped first and converted afterwards**.

**EventGeter from this repository.** EventGeter reads its own `EVENTGETER_*` locations. When EventWeaver imports
EventGeter (`eventweaver/eventgeter_bridge.py`: the Judge evaluation and the FrankenMotion rulers), every
`EVENTGETER_*` location you have not set is pointed at the EventWeaver one (`EVENTGETER_CHECKPOINTS` at
`$EVENTWEAVER_CHECKPOINTS`, `EVENTGETER_DATA_ROOT` at the data root, `EVENTGETER_MOTION16`, `EVENTGETER_SMPL_DIR`), so
both read the same files. When you run EventGeter's own scripts (steps 1 and 2 below), pass the paths explicitly as
shown.

    G=third_party_src/EventGeter

## 1. Motion (EventGeter)

Build motion16 from your HumanML3D copy as described in EventGeter's `docs/DATA.md`, section 1 (HumanML3D to motion18
with `split_motion`, then motion18 to motion16):

    python $G/scripts/build_motion16.py --src datasets/HumanML3D/motion18 --out datasets/HumanML3D/motion16

On 3,000 files (1,500 original, 1,500 mirrored) the rebuilt arrays are bitwise equal to the authors' cache.

**SMPL forward-kinematics assets** (only needed by the six-part VAE trainer's diagnostics):

    python scripts/build_smpl_fk_assets.py        # writes $EVENTWEAVER_SMPL_DIR/smpl_fk_assets.npz

## 2. Parse the captions (EventGeter)

    python $G/scripts/parse_texts.py --texts-dir datasets/HumanML3D/texts \
        --output datasets/eventweaver/inputs/text_events/events.jsonl

EventGeter loads its parser with NLTK hidden, as for every event set in the paper, and records the parser version in
every output (EventGeter's `docs/DATA.md`).

**Parser versions.** The parser keeps being improved. The paper's events come from two earlier internal versions,
referred to in code comments by their internal commit ids: **6717271** (the event export) and **258b332** (the
controlled left/right rewriting of the direction cleaning). These ids are not commits of the public repository. A
current version can split or name a few events differently: with EventGeter at `05acb33` (December 2026), 1,720 of
117,702 events of the training sequences (1.46%) and 459 of 43,985 training event clips (1.04%) do not align with the
released annotations. Step 3 handles this explicitly; nothing is dropped silently.

## 3. Assemble the data root

    python scripts/prepare_data.py assemble --annotations <annotation package> \
        --texts datasets/HumanML3D/texts \
        --text-events datasets/eventweaver/inputs/text_events/events.jsonl \
        --out datasets/eventweaver

The annotation package stores every field derived from caption text as `null`. `assemble` restores them:

- **captions** from line *k* of `texts/<id>.txt` for record `humanml3d:v1:<id>:l<k>` (text before the first `#`);
- **event texts and slots** from your parser output of the same caption line, aligned with the annotated events by verb
  sequence. Events that do not align keep their annotated verb as text and get no slots; `ASSEMBLY.json` counts them and
  lists a sample. With the paper's parser version every event aligns;
- **141-D features** of every sequence shard and every event clip, cropped from motion16 and then converted.

With the paper's parser export, the assembled data root equals the one the paper used file by file (sequence indices
byte for byte, features bitwise; checked on all splits).

Contents of the data root:

```
datasets/long_sequence/{train,val,test}/index.jsonl     whole captions with [start, end), split, events
datasets/long_sequence/shards/<split>/{feat141.npy,offsets.npy}
datasets/event/{train,mirror_train,val,test}/{clips.jsonl,feat141.npy,offsets.npy,excluded.jsonl}
evaluation_inputs/                                       frozen event windows and text heads for scoring
splits/{train,val,test}_motion_ids.txt                   8,766 / 2,063 / 2,053 HumanML3D ids
judge_train/                                             Judge training labels (action dictionaries, direction frames)
inputs/text_events/events.jsonl                          your parser output
inputs/long_text_cache/texts.txt                         texts for the generator text cache (step 4)
ASSEMBLY.json                                            counts, alignment report
```

`excluded.jsonl` lists event clips whose window lies outside the caption's interval `[start, end)`
(`reason: outside_caption_interval`); they are not used by the generators. The event-level evaluators of the paper were trained before this exclusion (`docs/EVALUATION.md`).

## 4. Text caches

Frozen text embeddings in the file format of the official TMR (`scripts/build_text_cache.py`). The settings below are
the paper's; with them the generator cache is rebuilt byte for byte (a larger batch changes the padding and the floats).

    # generators (DistilBERT tokens of captions and event texts)
    python scripts/build_text_cache.py --texts-file datasets/eventweaver/inputs/long_text_cache/texts.txt \
        --skip-sent --batch-size 1 --workers 32 --threads-per-worker 1 --max-len 256 \
        --out-dir datasets/eventweaver/inputs/long_text_cache

    # event-level TMR scoring (event texts of val / test)
    python -m eventweaver.evaluation.event_tmr.texts --split val test --out event_texts.txt
    python scripts/build_text_cache.py --texts-file event_texts.txt --batch-size 1 --max-len 256 \
        --out-dir datasets/eventweaver/inputs/event_tmr_text_cache

The training caches of the two TMR evaluators are built the same way from `eventweaver.evaluation.sequence_tmr_texts`
and `eventweaver.evaluation.event_tmr.texts --negatives` (see their docstrings and `docs/TRAINING.md`). Text embeddings
computed on a different CPU can differ in the last digits (we measured up to 2.6e-5 on token vectors between two
clusters); the resulting metric differences were at most 6.0e-9.

## 5. Hard negatives of the event-level evaluator

    python scripts/build_event_tmr_negatives.py --annotations <annotation package>

Rebuilds the side / left-right negatives from the text-free specification against your restored event texts (a record
whose token does not match your parser's text is dropped and counted in `SUMMARY.json`).
