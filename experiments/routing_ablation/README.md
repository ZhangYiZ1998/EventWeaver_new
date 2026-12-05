# Event-routing ablation

Where an event acts in the part-latent +EventWeaver backbone. The event set, the event text vectors, the aggregation,
the fusion block and the backbone are those of the full model; only the time span and the body parts an event is
routed to change (`routing.py`):

| arm | routing | meaning |
|---|---|---|
| B0  | no event branch | caption-only part-latent backbone (`scripts/generate_part_latent.py`, caption-only checkpoint) |
| F0  | no event (all-zero condition, fusion block kept) | |
| E00 | whole sequence, all six parts | global event |
| E10 | event time span, all six parts | temporal routing only |
| E01 | whole sequence, event parts | part routing only |
| E11 | event time span and event parts | the released +EventWeaver model |

Pairs: F0-B0, E00-F0, E10-E00, E01-E00, E11-E10, E11-E01, plus E11-B0 (full model vs caption-only); interaction
(E11 - E10) - (E01 - E00).

## Reproduce

1. **Train** the four ablation arms with the arguments of the released +EventWeaver model (single training seed 0); E11
   and B0 are the released checkpoints.

       python experiments/routing_ablation/train.py --route-mode E10 <event_fusion.train arguments>

   A checkpoint records its routing mode and the sha256 of `routing.py` / `train.py`; resuming under another mode is refused.

2. **Generate** the test set for each generation seed K (the paper uses K = 0..19). All arms of one seed share the
   caption pool, batch layout and per-batch seeds, so they pair sample by sample.

       # B0 and E11 (the released checkpoints)
       python scripts/generate_part_latent.py prepare --b0-checkpoint <b0 best_ema.pt> --e1-checkpoint <e11 best_ema.pt> --seed K --run <dir>
       python scripts/generate_part_latent.py run --plan <dir>/plan.json --arm b0
       python scripts/generate_part_latent.py run --plan <dir>/plan.json --arm e1
       # F0, E00, E10, E01
       python experiments/routing_ablation/generate.py prepare --route-mode E10 --checkpoint <e10 best_ema.pt> --seed K --run <dir_e10>
       python experiments/routing_ablation/generate.py run --plan <dir_e10>/plan.json

3. **Score** each seed with the comparison pipeline (`scripts/evaluate.py compare`, CPU only; a two-arm comparison
   takes about 30 min on 32 cores, and the time grows with the number of arms):

       python scripts/evaluate.py compare \
           --arm B0=<b0 bank> --arm F0=<f0 bank> --arm E00=<...> --arm E10=<...> --arm E01=<...> --arm E11=<e11 bank> \
           --pair F0-B0 --pair E00-F0 --pair E10-E00 --pair E01-E00 --pair E11-E10 --pair E11-E01 --pair E11-B0 \
           --out-dir runs/routing/seed_K

4. **Aggregate** the seeds:

       python experiments/routing_ablation/aggregate.py --run 0=runs/routing/seed_0 ... --run 19=runs/routing/seed_19 \
           --out runs/routing/summary

   writes `summary.json` (blocks `ablation` and `e11_b0`), `summary_ablation.md` and `summary_e11_b0.md`. A seed may
   be scored in several comparison runs (repeat `--run K=<dir>`); each arm and pair is read from the first run of that
   seed that contains it, and an arm present in two runs of one seed must give identical event-level readings.
   `--alias LABEL=ARM` maps run labels that differ from the arm names.

Reported statistics: mean and sample standard deviation (ddof = 1) over generation seeds; for every paired
difference, the number of seeds whose 95% interval excludes 0 (event-level differences: both event-level rulers, same
side). Event conditions are derived from the reference annotations (Oracle/GT-derived condition); the Judge readings are
diagnostics only.

## Provenance

The paper's routing-ablation table and the full-model-vs-caption-only row come from the research multi-seed summary
over 20 generation seeds. Run on the same scored comparison directories, `aggregate.py` reproduces that summary
exactly: all per-arm values, paired differences, interval counts and per-seed interaction intervals, with 0 differing
values.
