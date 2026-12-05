"""HumanML3D motion16 as a cropping 141-D motion store, for retraining the six-part VAE on HumanML3D.

The released ``part_vae.pt`` was trained on a different, larger motion corpus that is not part of this release
(see ``docs/CHECKPOINTS.md``). This store lets the VAE trainer (:mod:`eventweaver.latent.train_vae`) run on the
HumanML3D data that the rest of the release already uses; a VAE trained this way is a **HumanML3D variant**, not the
paper's VAE.

Interface (the two methods :class:`eventweaver.latent.data.MotionWindowDataset` uses)::

    st = HumanML3DStore()
    st.split("train")                       # DataFrame: sample_id, n_frames, domain_id, caption_l1
    st.feat141("000003", start=12, length=96)   # float32 (96, 141), cropped first, then converted

Conventions:
  * samples: the ids of ``<data root>/splits/<split>_motion_ids.txt``; for ``train`` each id is followed by its
    mirrored copy ``M<id>`` (the HumanML3D mirror files), ``val`` / ``test`` have no mirrors. Ids whose motion16 file
    is missing are listed in :attr:`HumanML3DStore.missing` and left out; the trainer logs them.
  * **crop first, then convert**: ``feat141(start, length)`` crops the motion16 frames and converts only the window,
    so the first frame of every window has delta heading = I and velocity = 0, as the length contract requires.
  * the floor height is the minimum joint height of the **whole** sequence, never of the window, so the height channel
    ``[140]`` of a window equals that of the same frames converted whole.
  * height channel convention: ``[140]`` is pelvis height above the floor (``eventweaver/motion/feat141.py``), not
    SMPL translation height; the two differ by a per-body constant.
  * whole sequences convert value by value as :func:`eventweaver.motion.feat141.motion16_to_141d`.
  * the VAE does not use text, so ``caption_l1`` is empty.
  * 30 fps, the frame rate of the motion16 cache and of the length contract.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from eventweaver import paths as _paths
from eventweaver.motion import repr141 as R141
from eventweaver.motion import smpl_tools as rt

N_JOINTS = 22
MIRROR_PREFIX = "M"
DOMAIN_ID = "humanml3d"
SPLITS = ("train", "val", "test")


class HumanML3DStore:
    """Cropping 141-D reader over the per-sample motion16 arrays.

    Args:
        motion_dir: directory of ``<id>.npy`` motion16 arrays ``(T, J>=22, 16)``. Default :func:`paths.motion16_dir`.
        split_dir: directory of ``<split>_motion_ids.txt``. Default ``<data root>/splits``.
        mirror_train: add ``M<id>`` after every training id.
    """

    def __init__(self, motion_dir: str | Path | None = None, split_dir: str | Path | None = None,
                 mirror_train: bool = True) -> None:
        self.motion_dir = Path(motion_dir) if motion_dir else _paths.motion16_dir()
        self.split_dir = Path(split_dir) if split_dir else _paths.data_root() / "splits"
        self.mirror_train = bool(mirror_train)
        if not self.motion_dir.is_dir():
            raise FileNotFoundError(f"motion16 directory not found: {self.motion_dir}")
        self.missing: dict[str, list[str]] = {}
        self._index: dict[str, pd.DataFrame] = {}

    def _path(self, sample_id: str) -> Path:
        return self.motion_dir / f"{sample_id}.npy"

    def split(self, name: str) -> pd.DataFrame:
        """Samples of one split, in file order (mirrors directly after their originals)."""
        if name not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {name!r}")
        if name not in self._index:
            f = self.split_dir / f"{name}_motion_ids.txt"
            if not f.is_file():
                raise FileNotFoundError(f"split file not found: {f}")
            ids = [s.strip() for s in f.read_text().splitlines() if s.strip()]
            if len(set(ids)) != len(ids):
                raise ValueError(f"{f} has duplicate ids")
            want = [y for s in ids for y in ((s, MIRROR_PREFIX + s) if name == "train" and self.mirror_train else (s,))]
            rows, missing = [], []
            for s in want:
                p = self._path(s)
                if not p.is_file():
                    missing.append(s)
                    continue
                shape = np.load(p, mmap_mode="r").shape
                if len(shape) != 3 or shape[1] < N_JOINTS or shape[2] < 12:
                    raise ValueError(f"{p}: expected (T, >={N_JOINTS}, >=12), got {shape}")
                rows.append((s, int(shape[0])))
            if not rows:
                raise ValueError(f"split {name!r}: no motion16 file found under {self.motion_dir}")
            self.missing[name] = missing
            self._index[name] = pd.DataFrame({"sample_id": [r[0] for r in rows],
                                              "n_frames": np.array([r[1] for r in rows], dtype=np.int64),
                                              "domain_id": DOMAIN_ID, "caption_l1": ""})
        return self._index[name]

    def feat141(self, sample_id: str, start: int = 0, length: int | None = None) -> np.ndarray:
        """Crop first, then convert; float32 ``(length, 141)``. A window outside the sequence raises (no truncation)."""
        m = np.asarray(np.load(self._path(sample_id)), dtype=np.float64)[:, :N_JOINTS]
        n = m.shape[0]
        length = n - start if length is None else int(length)
        if not (0 <= start and length > 0 and start + length <= n):
            raise ValueError(f"{sample_id}: window start={start} length={length} outside n_frames={n}")
        floor = float(m[:, :, rt.UP_AXIS].min())                   # whole sequence, not the window
        w = m[start:start + length]
        T = w.shape[0]
        aa = rt.matrix_to_axis_angle(rt.rot6d_to_matrix(w[:, :, 6:12]))
        arrays = {"n_frames": T, "global_orient": aa[:, 0], "body_pose": aa[:, 1:].reshape(T, 63),
                  "transl": w[:, 0, 0:3]}
        return R141.to_141d(arrays, floor=floor)
