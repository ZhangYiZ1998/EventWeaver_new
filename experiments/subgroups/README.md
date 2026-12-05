# Subgroup analysis

Where EventWeaver helps: the per-event change (+EventWeaver minus caption-only) of event-level R@1 (gallery 64) and of
the whole-body direction agreement ("Phys"), grouped by event properties, for the three paired backbones
(part-latent, MotionLab, CMDM) over 20 generation seeds.

1. **Export per-event scores**, once for the ground-truth event clips and once per paired bank pair (backbone, seed):

       python experiments/subgroups/export_per_event.py --gt --out-dir sub/GT
       python experiments/subgroups/export_per_event.py --base <caption-only bank.npz> --ew <+EventWeaver bank.npz> \
           --out-dir sub/pl_s00 [--check-event-tmr <eval_generated dir> --check-direction <direction.json> \
           --label base=<NAME> --label ew=<NAME>]

   The optional checks require the per-event values to reproduce the aggregates that
   `eventweaver.evaluation.event_tmr.eval_generated` and `eventweaver.evaluation.direction.run` wrote for the same banks.

2. **Aggregate** the seeds of each backbone (every backbone needs the same seeds):

       python experiments/subgroups/aggregate.py --gt-dir sub/GT \
           --run pl:0:sub/pl_s00 ... --run ml:0:sub/ml_s00 ... --run cm:0:sub/cm_s00 ... --out groups.json

3. **Table**: the LaTeX rows are generated from `groups.json`; no value is copied by hand.

       python experiments/subgroups/make_table.py --groups groups.json --out table_rows.tex

Groups (from the released test event clips; verb rank from the training clips): verb frequency, events per caption,
relation, event window length, low-confidence flag, macro average over verbs with >= 20 queries, all events. R@1
averages the per-event hit over the two event-level rulers; Phys is the share of events whose direction verdict is
"agree". Groups with fewer than 30 direction-scored events have no Phys cell.

## Provenance

The release scripts were checked against the research outputs of the paper's subgroup table. The per-event exports
(GT, part-latent and MotionLab seed 0) are equal array by array, and the part-latent seed-0 export reproduces the stored
event-level aggregates. The grouped output is equal (87 rows), and the generated table rows match the paper byte for byte.
