#!/usr/bin/env python3
"""Score generation banks with the paper's evaluators and summarise over generation seeds.

  # one generation seed: CMDM without / with EventWeaver
  python scripts/evaluate.py compare --arm CMDM=<run>/cmdm/bank.npz --arm CMDM_Event=<run>/cmdm_event/bank.npz \
      --pair CMDM_Event-CMDM --out-dir runs/comparison/cmdm_seed0
  # 20 seeds -> table numbers (also the --automatic input of experiments/human_study/make_tables.py)
  python scripts/evaluate.py aggregate --pair CMDM_Event-CMDM --runs runs/comparison/cmdm_seed{0..19} --out cmdm_20seeds.json

See eventweaver/evaluation/comparison.py for the stages and the statistics."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eventweaver.evaluation.comparison import main  # noqa: E402

if __name__ == '__main__':
    sys.exit(main())
