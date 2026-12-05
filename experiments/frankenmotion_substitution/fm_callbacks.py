"""Lightning callbacks of the FrankenMotion training wrapper (infrastructure only, no change to the training maths).

- RNGState: the checkpoint stores the global python / numpy / torch CPU / torch CUDA RNG and a resumed segment restores
  them in on_train_start. The official Lightning 2.0.9 checkpoints do not store the global RNG, while the shuffling and
  worker seeds of the training DataLoader (rand_mask, drop_cond) come from it, so without this a run trained in one go
  and a run trained in segments follow different random streams.
- StopAfterSeconds: at the end of an epoch, stop if elapsed + 1.2 x last epoch > budget (the checkpoint callback comes
  last, so this epoch's last.ckpt is still saved) and write STOPPED_BY_BUDGET.json for the next segment.
- StepStats: per epoch, train steps, median / p90 seconds per step, epoch seconds, CUDA peak memory, appended to
  fm_step_stats.jsonl.
"""
import json
import os
import random
import time

import numpy as np
import torch
from pytorch_lightning.callbacks import Callback


def _t0():
    return float(os.environ['FM_PROCESS_T0'])


class RNGState(Callback):
    def __init__(self, enabled: bool = True):
        # a resumed official train() rebuilds the callbacks from config.json on disk, so the switch of this segment
        # comes from FM_RNG_RESTORE (set by train.py for every segment)
        self.enabled = bool(enabled) and os.environ.get('FM_RNG_RESTORE', '1') == '1'
        self._pending = None

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        checkpoint['fm_rng'] = {
            'python': random.getstate(),
            'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }

    def on_load_checkpoint(self, trainer, pl_module, checkpoint):
        if self.enabled:
            self._pending = checkpoint['fm_rng']      # KeyError on a checkpoint without it: no silent resume

    def on_train_start(self, trainer, pl_module):
        if self._pending is None:
            return
        s = self._pending
        random.setstate(s['python'])
        np.random.set_state(s['numpy'])
        torch.set_rng_state(s['torch'])
        if s['cuda']:
            torch.cuda.set_rng_state_all(s['cuda'])
        self._pending = None
        print('[fm] global RNG state restored')


class StopAfterSeconds(Callback):
    def __init__(self, seconds: float, run_dir: str):
        # as above: the budget of this segment is FM_STOP_AFTER_SECONDS (set by train.py), the config value only records the first
        self.seconds = float(os.environ.get('FM_STOP_AFTER_SECONDS', seconds))
        self.run_dir = run_dir
        self._ep_t = None
        self._last = None

    def on_train_epoch_start(self, trainer, pl_module):
        self._ep_t = time.time()

    def on_train_epoch_end(self, trainer, pl_module):
        now = time.time()
        self._last = now - self._ep_t
        used = now - _t0()
        if self.seconds > 0 and used + 1.2 * self._last > self.seconds:
            trainer.should_stop = True
            rec = {'epoch': trainer.current_epoch, 'global_step': trainer.global_step,
                   'used_s': round(used, 1), 'last_epoch_s': round(self._last, 1), 'budget_s': self.seconds}
            with open(os.path.join(self.run_dir, 'STOPPED_BY_BUDGET.json'), 'w') as f:
                json.dump(rec, f)
            print('[fm] time budget used up, stopping after this epoch', rec)


class StepStats(Callback):
    def __init__(self, run_dir: str):
        self.run_dir = run_dir
        self._steps = []
        self._t = None
        self._ep_t = None

    def on_train_epoch_start(self, trainer, pl_module):
        self._steps = []
        self._ep_t = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self._t = time.time()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._steps.append(time.time() - self._t)

    def on_train_epoch_end(self, trainer, pl_module):
        st = np.asarray(self._steps)
        rec = {
            'epoch': trainer.current_epoch, 'global_step': trainer.global_step, 'n_steps': int(st.size),
            'step_s_median': float(np.median(st)) if st.size else None,
            'step_s_p90': float(np.percentile(st, 90)) if st.size else None,
            'epoch_s_incl_val': round(time.time() - self._ep_t, 2),
            'cuda_peak_alloc_gib': (torch.cuda.max_memory_allocated() / 2**30) if torch.cuda.is_available() else None,
            'process_elapsed_s': round(time.time() - _t0(), 1),
        }
        with open(os.path.join(self.run_dir, 'fm_step_stats.jsonl'), 'a') as f:
            f.write(json.dumps(rec) + '\n')
