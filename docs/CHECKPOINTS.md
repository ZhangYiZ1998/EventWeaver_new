# Checkpoints and statistics

The weights are attached to the `v1.0` releases of this repository and of EventGeter (the Judge). Each archive holds
one group directory; unpack all of them into `$EVENTWEAVER_CHECKPOINTS` (default: `checkpoints/` in the repository
root):

| Archive | Bytes | sha256 | Contents |
|---|---:|---|---|
| [`eventgeter_extraction_v1.tar`](https://github.com/ZhangYiZ1998/EventGeter/releases/download/v1.0/eventgeter_extraction_v1.tar) | 644,720,640 | `d48bc3ae015b6fbf77b19002735bd54857632140eeff315d819303c4ced1afaf` | `extraction/` (Judge, from the EventGeter release) |
| [`eventweaver_generators_v1.tar`](https://github.com/ZhangYiZ1998/EventWeaver_new/releases/download/v1.0/eventweaver_generators_v1.tar) | 1,515,499,520 | `cc122b1e4f3c53b574223ebab790456b31ef0f18d569691e99b256034652e511` | `generators/` |
| [`eventweaver_planner_v1.tar`](https://github.com/ZhangYiZ1998/EventWeaver_new/releases/download/v1.0/eventweaver_planner_v1.tar) | 10,424,320 | `e1b729970b4fc1e0a0645c5d73bdc40714f2edfebb10283840daccd4bcc27396` | `planner/` |
| [`eventweaver_evaluators_v1.tar`](https://github.com/ZhangYiZ1998/EventWeaver_new/releases/download/v1.0/eventweaver_evaluators_v1.tar) | 579,440,640 | `2b55831ffcb87976e2508125e279a27ca6cb75e3a6fc7479747f3a4b2e066c2e` | `evaluators/` |

    mkdir -p checkpoints && for f in eventgeter_extraction_v1.tar eventweaver_{generators,planner,evaluators}_v1.tar; do
        tar -xf "$f" -C checkpoints; done

The resulting layout:

```
checkpoints/
  extraction/   Judge checkpoint and its statistics (read by EventGeter, see below)
  generators/   six-part VAE, 141-D statistics and the three +EventWeaver generators
  planner/      caption-only event span planner
  evaluators/   whole-sequence and event-level TMR evaluators, shared 141-D normaliser
```

Only the **+EventWeaver** generators are released. The caption-only baselines are trained with the same entry points
(`docs/TRAINING.md`); they are needed for the paired comparisons, and the MotionLab +EventWeaver generation step pairs
itself with a caption-only MotionLab generation plan.

## Files

| Group / file | Bytes | sha256 | Used by |
|---|---:|---|---|
| `extraction/J141V3_dir_s0_consolidated.ckpt` | 644,079,994 | `bf4364efb4f089aa65e1d808d7ff32363757090dd0d72bae216f8e74590dec4f` | Judge evaluation (`eventweaver.evaluation.eventjudge`, through EventGeter) |
| `extraction/feat141_judge_norm.npz` | 2,758 | `6a3ce0bfd12b199752616f471ea119ce1f684afbf81de2e9d2aa35ef34c101eb` | Judge 141-D normalisation |
| `extraction/action_dic.pkl` | 622,797 | `3a4dc6f6281c5b558f2e1ba32e12eb12c02b39363e4513700bf967e29dbd0afe` | legacy action dictionary (verb lemmas, motion ids, frame spans; no caption text) |
| `extraction/mean_new.npy` | 3,456 | `4e6f9665cfba6a7f1b07f420b9458a27bb214e6e323091cf9594654e7bd51a39` | legacy Judge statistics |
| `extraction/std_new.npy` | 3,456 | `95c68f0bb609e6120c6a8e1fe663f6dbcee27c6081b2d9b69704606e71b557a6` | legacy Judge statistics |
| `generators/part_vae.pt` | 113,495,602 | `8c5f8ff064468ea6219280ca147228572e2bcf100cc4b3ac7579a6bdb8865d7e` | frozen six-part VAE of the part-latent and CMDM backbones |
| `generators/feat141_norm.npz` | 1,628 | `55c6d0fe1844138c02dc52cbec24a3b353e4eb6b3b6211473d53a240f7403acd` | 141-D normalisation of the generators |
| `generators/part_latent_eventweaver.pt` | 251,574,888 | `67a63545e81a245f8cc995d8a443c820389f7a51d6dfbe243d1ba13d8deee67c` | part-latent +EventWeaver (EMA weights) |
| `generators/cmdm_eventweaver.pt` | 166,939,166 | `a0e7d6a97927dcdca410fd4d52e3cba259765de1f934a28d0bcdbd74c475f7f4` | CMDM +EventWeaver |
| `generators/motionlab_eventweaver.pt` | 983,473,484 | `be16433b281539e6f30012cd08dab2631a1a43d377a5322fc7ce6742588cf61a` | MotionLab +EventWeaver (EMA weights of the denoiser) |
| `planner/event_span_planner.pt` | 10,418,354 | `a3baa08023a10db22c368cbb147ea7246787a39e82864ff926325abb0e9b3ad3` | caption-only planner (`eventweaver.planner`) |
| `evaluators/sequence_tmr.ckpt` | 193,134,584 | `65853d3240d5b37e36f13fe6f56e930e5879b4cc1dfadb9c202a98e5fc010483` | whole-sequence TMR evaluator |
| `evaluators/event_tmr/side_dirlr_seed0_best.ckpt` | 193,147,891 | `557b127e2087594897f1cb5348e9f2db072019bae286d963cf9142c2db293384` | event-level TMR evaluator, seed 0 |
| `evaluators/event_tmr/side_dirlr_seed1_best.ckpt` | 193,147,891 | `ff63dd922f0d1d7c98bd0663cbcebacd06ee13253c6416dd5cb6e9638f1c03f5` | event-level TMR evaluator, seed 1 |
| `evaluators/tmr_normalizer/mean.pt` | 1,677 | `75ea5ffe5a982e7f5cd5c34478545f9273b8da5d7477d1f1e878b462f7f01c58` | 141-D normaliser of both TMR evaluators |
| `evaluators/tmr_normalizer/std.pt` | 1,672 | `c40919ac66f25b7bfe008ceb32228f24e8d87f63e7f3d4120c36afa6c17dc750` | 141-D normaliser of both TMR evaluators |

The extraction assets are checked against EventGeter's `eventgeter/extraction/configs/ASSETS.json` every time the Judge
is loaded; EventGeter reads them from `$EVENTWEAVER_CHECKPOINTS/extraction` when it is imported from this repository
(`docs/DATA.md`). The generator and planner hashes are also listed in the `ASSETS.json` next to their code. To check a download by hand:

```bash
cd checkpoints && sha256sum generators/part_vae.pt    # compare with the table
```

## Provenance notes

- **Six-part VAE (`part_vae.pt`).** The released VAE was trained on a larger motion corpus of SMPL motions that is not
  part of this release, not on HumanML3D. `eventweaver/latent/train_vae.py` trains the same architecture with the same
  recipe on HumanML3D motion16; a VAE trained with it is a HumanML3D variant and is **not** the released file.
  The released VAE was trained under the length contract `eventweaver/latent/configs/length_contract_vae_v1.yaml`
  (the trainer's default).
- **Generators.** Each +EventWeaver generator is the checkpoint the paper's generation runs used: the EMA weights with
  the lowest EMA validation loss (`best_ema.pt`) of a 100,000-update run with seed 0.
- **Judge.** `J141V3_dir_s0_consolidated.ckpt` is the result of the three-step training chain in EventGeter's
  `docs/TRAINING.md`.
- **Evaluators.** The event-level evaluators were trained on the event clip library *including* the clips that the
  released annotations list as excluded; see `docs/EVALUATION.md`.
- **Not distributed.** SMPL-derived files (`smpl_fk_assets.npz`, the SMPL body model) and anything containing
  HumanML3D caption text; see `docs/DATA.md` for how to build them locally.
