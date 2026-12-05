# Third-party notices

The code of this repository is under the MIT license (`LICENSE`), except for the parts listed here, which keep their
own terms.

## Included in this repository

| Directory | Origin | License |
|---|---|---|
| `eventweaver/_vendor/cmdm/` | Subset of CMDM (Causal Motion Diffusion Models), upstream commit `7fac27e` | CC0 1.0 (`LICENSE.txt`); the components it lists in `NOTICE.txt` keep their licenses |
| `eventweaver/evaluation/tmr/` | TMR, [github.com/Mathux/TMR](https://github.com/Mathux/TMR) @ `6d74688` | MIT, Copyright (c) 2023 Mathis Petrovich (`LICENSE`) |
| `experiments/frankenmotion_substitution/` | Wraps FrankenMotion, [github.com/Coral79/FrankenMotion-Code](https://github.com/Coral79/FrankenMotion-Code) @ `6ea7d9d` | **FrankenMotion license: non-commercial research, education and artistic use only** (`LICENSE` in that directory) |
| `third_party/motionlab/eventweaver_motionlab.patch` | Our changes to MotionLab | MIT (ours); see below |

## Fetched, not redistributed

| Dependency | How it is obtained | Notes |
|---|---|---|
| MotionLab, [github.com/Diouo/MotionLab](https://github.com/Diouo/MotionLab) @ `8b2f7b3` | `scripts/fetch_motionlab.sh` clones it and applies our patch | The upstream repository declares no license, so its code is not included here. The patch holds our changes to one file and one added file, with the usual unified-diff context lines. |
| FrankenMotion @ `6ea7d9d` | `scripts/fetch_frankenmotion.sh` | Non-commercial license, see above. |
| EventGeter (semantic event parser, Judge, extraction), [github.com/ZhangYiZ1998/EventGeter](https://github.com/ZhangYiZ1998/EventGeter) | `git clone` (docs/DATA.md) | Its own license (MIT; its `examples/frankenstein` is under FrankenMotion's license). |
| Pretrained text encoders (DistilBERT, all-mpnet-base-v2, CLIP ViT-B/32) | downloaded by `transformers` / `clip` | Their own licenses. |

## Data and body models (not redistributed)

HumanML3D, AMASS, FrankenStein and the SMPL / SMPL+H body models are used under their own licenses and must be obtained
from their providers (`docs/DATA.md`). The released annotations contain no HumanML3D caption text; captions and event
texts are restored locally from your copy.
