# Human studies

Scoring code of the two human studies in the paper appendix. **Only the code is released.** The rating bundles, the
internal manifests (which map the blind A/B sides to methods) and the raters' answers are not distributed.

| script | study |
|---|---|
| `score_pairs.py` | generation comparison: CMDM without vs with EventWeaver (whole-caption pairs, Judge-discordant pairs, attribute items, controls) |
| `per_rater.py` | per-rater readings and pairwise raw agreement of the generation comparison |
| `score_boundary.py` | check of the extracted event windows (does the clip show the event?) |
| `make_tables.py` | appendix tables and paragraphs, read from the scorer outputs and the held-out parser results (`--check PAPER_ROOT` compares them with a paper checkout instead of writing) |
| `pair_stats.py`, `common.py` | shared statistics (answer mapping, item bootstrap, Gwet AC1) |

Each scorer starts with hard checks: acceptance-file hash and version as recorded when the bundle was built, results
belonging to their bundle, one record per item, valid answers, no repeated participant. If any check fails it exits with
code 2 and writes no readings. Protocols, exclusion rules (control items), majority labels, bootstrap (2000 resamples,
seed 0) and the preregistered vs two-rater readings are described in each script's docstring.

    python -m experiments.human_study.score_pairs --full-internal .. --full-results .. --attr-internal .. --attr-results .. \
        --legacy-internal .. --legacy-results .. --study-root DIR --out DIR [--min-raters 2]
    python -m experiments.human_study.score_boundary --internal .. --results .. --acceptance .. --object-verbs object_verbs.json \
        --legacy-internal .. --legacy-results .. --out DIR [--min-raters 2]

## Provenance

On the original study files, the release scorers reproduce the research analysis outputs value for value. The generated
appendix tables match the paper byte for byte, and the generated paragraphs and conclusion sentences each occur once in
the paper text. Positive controls: flipping the A/B side, emptying the object-verb list, and using a wrong
acceptance file all change the readings or are refused.
