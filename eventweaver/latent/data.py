"""Data assembly: length contract + discrete bucketing + crop first, then convert.

Implements the length contract (``eventweaver/latent/configs/length_contract*.yaml``).
The contract parameters are read from that yaml, not hard-coded here -- changing the contract means changing the yaml.

The two rules that fail most silently
------------------------
1. **crop first, then convert**: ``to_141d`` makes the first frame of a window have ``delta C = I`` and ``v = 0``. Converting the whole sequence and then slicing gives
   windows whose first frame has a non-identity heading increment and non-zero velocity, unlike the generator's own starting point.
   Shape, dtype and loss magnitude look normal. Hence this module only calls
   ``store.feat141(sid, start=..., length=...)``.
2. **y_floor is the whole-sequence value**: the minimum height over all frames and joints of the whole sequence,
   never recomputed from the crop window. The store passes the whole-sequence value; this module does not override it.
"""

from __future__ import annotations

import sys
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Iterator, Sequence

import numpy as np
import torch
import yaml
from torch.utils.data import Dataset, Sampler

from .seeding import derive_seed

__all__ = ["LengthContract", "MotionWindowDataset", "DiscreteBucketBatchSampler",
           "DistributedBucketBatchSampler", "collate_windows"]

DEFAULT_CONTRACT_PATH: Final[Path] = Path(__file__).resolve().parent / "configs" / "length_contract.yaml"


@dataclass(frozen=True)
class LengthContract:
    """Code-side view of ``length_contract.yaml``.

    Attributes:
        downsample: temporal downsampling factor of the VAE (4).
        block: ``num_frame_per_block`` of the transport (3).
        frame_quantum: ``downsample * block`` (12). Padded lengths within a batch must be multiples of it.
        w_max: crop limit per sample (frames).
        t_pad_grid: allowed padding buckets (frames), ascending.
    """

    downsample: int
    block: int
    frame_quantum: int
    w_max: int
    t_pad_grid: tuple[int, ...]

    @classmethod
    def load(cls, path: Path | str | None = None) -> "LengthContract":
        spec = yaml.safe_load(Path(path or DEFAULT_CONTRACT_PATH).read_text(encoding="utf-8"))
        c, b = spec["constants"], spec["batching"]
        obj = cls(
            downsample=int(c["DOWNSAMPLE"]),
            block=int(c["BLOCK"]),
            frame_quantum=int(c["FRAME_QUANTUM"]),
            w_max=int(c["W_MAX"]),
            t_pad_grid=tuple(sorted(int(g) for g in b["T_PAD_GRID"])),
        )
        obj.validate()
        return obj

    def validate(self) -> None:
        """Check the contract's self-consistency. A broken contract is caught here, earlier than a training crash."""
        if self.frame_quantum != self.downsample * self.block:
            raise ValueError(
                f"FRAME_QUANTUM={self.frame_quantum} != DOWNSAMPLE*BLOCK="
                f"{self.downsample * self.block}"
            )
        for g in self.t_pad_grid:
            if g % self.frame_quantum:
                raise ValueError(f"bucket {g} is not a multiple of {self.frame_quantum}")
            if (g // self.downsample) % self.block:
                raise ValueError(f"the latent count of bucket {g} is not a multiple of {self.block}")
        if self.t_pad_grid[-1] != self.w_max:
            raise ValueError(f"the top bucket {self.t_pad_grid[-1]} should equal W_MAX={self.w_max}")

    def effective_length(self, n_frames: int) -> int:
        """Contract step 1: the number of frames ``L`` a sample contributes, always a multiple of ``downsample``."""
        if n_frames >= self.w_max:
            return self.w_max
        return (n_frames // self.downsample) * self.downsample

    def bucket(self, length: int) -> int:
        """Contract step 3: map ``L`` to the smallest bucket not below it."""
        i = bisect_left(self.t_pad_grid, length)
        if i == len(self.t_pad_grid):
            raise ValueError(f"length {length} exceeds the top bucket {self.t_pad_grid[-1]}")
        return self.t_pad_grid[i]


class MotionWindowDataset(Dataset):
    """141-D windows following the length contract.

    Args:
        split: ``"train"`` / ``"val"`` / ``"test"``.
        global_seed: global seed of the run, must be written into the checkpoint.
        contract: length contract; defaults to the frozen yaml.
        caption_level: which text level, default ``1``.
        store: motion source with ``split(name)`` and ``feat141(sid, start, length)``; default :class:`eventweaver.data.humanml3d_store.HumanML3DStore`.
        text_cache: a ``TextConditionCache`` holding only the memmap (``load_index=False``).
            If given, ``__getitem__`` **also fetches the text embedding**, so the disk read happens in the
            DataLoader worker, hidden by prefetching behind the GPU computation of the previous step. Without it nothing changes
            and the caller fetches the text in the training loop.
        text_rows: int32 row table aligned with ``sample_ids``, built once in the main process and passed in.
            With ``keep_sample_ids`` this table is **filtered by the same mask** (it is aligned with the original split order).
        keep_sample_ids: keep only these ``sample_id`` (in their original order). ``None`` = the whole split.
            An id in the list that is not in this split **raises**, it is never dropped silently.
            Workers therefore need not each hold a 44 MB index dict.

    Note:
        ``train`` uses random crop starts (covering long sequences over epochs), ``val``/``test``
        use the deterministic start 0. :meth:`set_epoch` makes the random start change with the epoch,
        still exactly reproducible from ``(global_seed, sample_id, epoch)``.
    """

    def __init__(
        self,
        split: str,
        global_seed: int = 0,
        contract: LengthContract | None = None,
        caption_level: int = 1,
        store: object | None = None,
        text_cache: object | None = None,
        text_rows: np.ndarray | None = None,
        keep_sample_ids: object | None = None,
    ) -> None:
        if store is None:
            from eventweaver.data.humanml3d_store import HumanML3DStore  # noqa: PLC0415

            store = HumanML3DStore()
        self.store = store
        self.contract = contract or LengthContract.load()
        self.split = split
        self.global_seed = int(global_seed)
        self.caption_level = int(caption_level)
        self._epoch = 0

        index = store.split(split)
        # ------------------------------------------------------------------
        # keep_sample_ids: keep only the given sample_id (in this split's original order),
        # for restricting a split to a manifest.
        # **Not passing it = identical value by value to before this parameter existed**.
        # Crop starts and VAE posterior seeds are both derived by `derive_seed(global_seed, sample_id, epoch)`,
        # **by sample_id, not by index**, so filtering out other samples does not change the data the remaining samples get.
        # ------------------------------------------------------------------
        self.keep_sample_ids: list[str] | None = None
        if keep_sample_ids is not None:
            want = set(keep_sample_ids)
            if not want:
                raise ValueError("keep_sample_ids must not be empty")
            have = set(index["sample_id"].tolist())
            missing = want - have
            if missing:
                raise ValueError(
                    f"{len(missing)} ids of keep_sample_ids are not in split='{split}'"
                    f" (e.g. {sorted(missing)[:3]}). Dropping them silently would shrink the training set unnoticed, so this raises.")
            mask = index["sample_id"].isin(want).to_numpy()
            index = index[mask].reset_index(drop=True)
            self.keep_sample_ids = index["sample_id"].tolist()
            if text_rows is not None:
                text_rows = np.asarray(text_rows, dtype=np.int32)[mask]
        self.sample_ids: list[str] = index["sample_id"].tolist()
        self.n_frames: np.ndarray = index["n_frames"].to_numpy()
        self.domain_ids: list[str] = index["domain_id"].tolist()
        self.captions: list[str] = index[f"caption_l{self.caption_level}"].tolist()
        self.lengths: np.ndarray = np.array(
            [self.contract.effective_length(int(n)) for n in self.n_frames], dtype=np.int64
        )

        # text embeddings: fetched in the worker if given, otherwise unchanged behaviour.
        # Both **must be given together** -- giving only one is a configuration error, and a silent fallback would make it
        # look as if the optimisation were active while the main process still reads from disk (no error, just slow).
        if (text_cache is None) != (text_rows is None):
            raise ValueError("text_cache and text_rows must be given together or both omitted")
        self.text_cache = text_cache
        self.text_rows = None if text_rows is None else np.asarray(text_rows, dtype=np.int32)
        if self.text_rows is not None and len(self.text_rows) != len(self.sample_ids):
            raise ValueError(
                f"text_rows length {len(self.text_rows)} != number of samples {len(self.sample_ids)}. "
                "The table must be aligned position by position with this split's sample_ids; misalignment gives samples someone else's text condition -- "
                "shapes and loss magnitudes would look normal.")

    # ------------------------------------------------------------------
    def attach_text(self, text_cache: object, text_rows: np.ndarray) -> None:
        """Attach the text row fetcher after construction (building the row table needs ``self.captions``).

        Same checks as the constructor arguments: attaching only one, or a table of the wrong length, raises.
        """
        if text_cache is None or text_rows is None:
            raise ValueError("attach_text needs both arguments")
        rows = np.asarray(text_rows, dtype=np.int32)
        if len(rows) != len(self.sample_ids):
            raise ValueError(
                f"text_rows length {len(rows)} != number of samples {len(self.sample_ids)}. "
                "Misalignment gives samples someone else's text condition, and shapes and loss magnitudes would look normal.")
        self.text_cache = text_cache
        self.text_rows = rows

    def set_epoch(self, epoch: int) -> None:
        """Switch the epoch. Affects random crop starts and posterior sampling seeds, which share one derived seed."""
        self._epoch = int(epoch)

    @property
    def epoch(self) -> int:
        return self._epoch

    def __len__(self) -> int:
        return len(self.sample_ids)

    def _crop_start(self, i: int) -> int:
        """Crop start of contract step 1. Random for train, always 0 for val/test."""
        n, L = int(self.n_frames[i]), int(self.lengths[i])
        if n <= L or self.split != "train":
            return 0
        seed = derive_seed(self.global_seed, self.sample_ids[i], self._epoch)
        return int(np.random.default_rng(seed).integers(0, n - L + 1))

    def __getitem__(self, i: int) -> dict[str, object]:
        L = int(self.lengths[i])
        start = self._crop_start(i)
        # crop first, then convert: the window goes to feat141; never convert the whole sequence and slice
        feat = self.store.feat141(self.sample_ids[i], start=start, length=L)
        # a store that truncated silently at the end (e.g. `b = min(n, start+length)`) would be protected
        # only by the caller's arithmetic (`start <= n - L`). Hence one more hard assertion here:
        # if fewer than L frames come back, the downstream `valid_frames=L` would treat padding as valid --
        # better fail loudly than compute wrongly in silence.
        if feat.shape[0] != L:
            raise RuntimeError(
                f"{self.sample_ids[i]}: requested {L} frames (start={start}), got {feat.shape[0]}. "
                "The store truncated silently, so the length-contract arithmetic is broken.")
        item = {
            "sample_id": self.sample_ids[i],
            "feat": torch.from_numpy(np.ascontiguousarray(feat)).float(),
            "length": L,
            "crop_start": start,
            "text": self.captions[i],
            "domain_id": self.domain_ids[i],
        }
        if self.text_cache is not None:
            # this is the disk read moved out of the main process. It runs in the worker,
            # overlapping the GPU computation; the text is not cropped with the motion, the whole text is taken.
            item["text_emb"] = self.text_cache.emb_row(int(self.text_rows[i]))
        return item


class DiscreteBucketBatchSampler(Sampler[list[int]]):
    """Discrete bucketing: the samples of one batch fall into one bucket.

    ``T_pad`` is set by the longest sample of the batch, so "mixing the buckets in fixed proportions in every batch" is equivalent to always computing at the longest bucket
    (measured relative compute 1.000). Restricting every batch to one bucket leaves only a few tensor shapes,
    the caching allocator can reuse blocks, peak memory is the same as without bucketing, and relative compute drops (0.695 with 4 buckets).

    Args:
        lengths: valid length ``L`` of each sample.
        contract: length contract.
        batch_size: fixed batch size.
        shuffle: reshuffle every epoch (``True`` for train).
        drop_last: drop the last partial batch of each bucket. Default ``False``,
            i.e. at most ``len(t_pad_grid)`` smaller batches per epoch.
        seed: base of the shuffle seed.
    """

    def __init__(
        self,
        lengths: Sequence[int],
        contract: LengthContract,
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 0,
    ) -> None:
        super().__init__()   # Sampler(data_source) was removed after torch 2.2; it was unused before that
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        self.contract = contract
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self._epoch = 0

        self._start_batch = 0

        self.buckets: dict[int, list[int]] = {g: [] for g in contract.t_pad_grid}
        for i, L in enumerate(lengths):
            self.buckets[contract.bucket(int(L))].append(i)

    def set_epoch(self, epoch: int, start_batch: int = 0) -> None:
        """Set the epoch, and optionally **the batch within the epoch to start from**.

        Args:
            epoch: epoch number; it is part of the shuffle seed, so the batch sequence of an epoch is deterministic.
            start_batch: number of batches to skip. **Segmented resumed training must pass it** --
                otherwise a resumed run restarts at batch 0, feeding the data of the previous segment again
                and skipping what it should see. A resume check caught exactly this:
                resumed vs uninterrupted differed by 2.3e-4 in recon at step 60 (0.9% relative).
        """
        self._epoch = int(epoch)
        self._start_batch = int(start_batch)

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self._epoch)
        batches: list[list[int]] = []
        for g in self.contract.t_pad_grid:
            idx = np.array(self.buckets[g], dtype=np.int64)
            if idx.size == 0:
                continue
            if self.shuffle:
                rng.shuffle(idx)
            n_full = len(idx) // self.batch_size
            for k in range(n_full):
                batches.append(idx[k * self.batch_size:(k + 1) * self.batch_size].tolist())
            rest = idx[n_full * self.batch_size:]
            if len(rest) and not self.drop_last:
                batches.append(rest.tolist())
        if self.shuffle:
            # interleave the batch order of the buckets, so batch content does not correlate with training progress
            rng.shuffle(batches)
        if self._start_batch:
            batches = batches[self._start_batch:]
        return iter(batches)

    def __len__(self) -> int:
        n = 0
        for idx in self.buckets.values():
            n += len(idx) // self.batch_size
            if len(idx) % self.batch_size and not self.drop_last:
                n += 1
        return n


def collate_windows(
    items: Sequence[dict[str, object]], contract: LengthContract
) -> dict[str, object]:
    """Stack samples of one bucket into a batch, right-padded to the bucket length.

    Padding value 0. Padded positions take part in no loss -- every reduction goes through
    the masked path of :func:`eventweaver.latent.vae_loss.six_part_vae_loss`.

    Raises:
        ValueError: the batch spans several buckets (bucketing bypassed), or a sample exceeds the top bucket.
    """
    lengths = [int(it["length"]) for it in items]
    buckets = {contract.bucket(L) for L in lengths}
    if len(buckets) != 1:
        raise ValueError(
            f"one batch contains several buckets {sorted(buckets)}. "
            "collate must be used with DiscreteBucketBatchSampler; "
            "mixing buckets makes T_pad the batch maximum and cancels the whole benefit of bucketing."
        )
    t_pad = buckets.pop()
    feat_dim = int(items[0]["feat"].shape[-1])

    batch = torch.zeros(len(items), t_pad, feat_dim, dtype=torch.float32)
    for i, it in enumerate(items):
        f = it["feat"]
        batch[i, : f.shape[0]] = f

    out = {
        "feat": batch,                                                   # [B, T_pad, 141]
        "valid_frames": torch.tensor(lengths, dtype=torch.long),         # [B]
        "valid_latents": torch.tensor(
            [L // contract.downsample for L in lengths], dtype=torch.long
        ),
        "t_pad": t_pad,
        "sample_ids": [str(it["sample_id"]) for it in items],
        "texts": [str(it["text"]) for it in items],
        "domain_ids": [str(it["domain_id"]) for it in items],
        "crop_starts": [int(it["crop_start"]) for it in items],
    }
    # text condition: present only when the Dataset has a text_cache. The padding convention **reuses verbatim**
    # `TextConditionCache.pad_rows` instead of a second copy here -- two padding implementations would diverge sooner or later,
    # and after diverging cond would still have the right shape and magnitude, only misaligned content, silently.
    if "text_emb" in items[0]:
        from .text_cond import TextConditionCache  # noqa: PLC0415

        cond, mask = TextConditionCache.pad_rows([it["text_emb"] for it in items])
        out["cond"] = torch.from_numpy(cond)                             # [B, Lc, 768]
        out["text_mask"] = torch.from_numpy(mask)                        # [B, Lc] bool
    return out


class DistributedBucketBatchSampler(Sampler[list[int]]):
    """Split the batches of :class:`DiscreteBucketBatchSampler` across ranks (for DDP).

    Three design points, each against a way of writing it that **fails silently or hangs**:

    1. **global batches are split within one bucket**. Global batches of ``batch_size * world_size`` are formed first (still one bucket),
   then segment ``rank`` goes to this process. So all ranks get the same ``T_pad`` at the same step and
   the load is balanced; otherwise one rank runs T'=48 and another T'=12, and the fast one waits in all-reduce.
    2. **all ranks take exactly the same number of steps**. The inner sampler uses ``drop_last=True``,
   so every global batch is full. Unequal step counts make DDP **hang** at the end of the epoch
   (the extra rank waits forever in all-reduce).
    3. **all ranks use the same seed**. The global batch lists must be identical value by value for the split to make sense;
   shuffling per rank would duplicate and drop samples at the same time.

    Args:
        lengths: valid length ``L`` of each sample.
        contract: length contract.
        batch_size: batch size **per rank** (not the global batch).
        num_replicas: world size.
        rank: rank of this process.
        shuffle: reshuffle every epoch.
        seed: base of the shuffle seed, identical on all ranks.

    Note:
        Dropped samples: per epoch and bucket at most ``batch_size*num_replicas - 1``.
        Measured (567,448 training sequences, 160 per GPU, 2 GPUs): 728 samples per epoch = **0.13%**,
        and because of the reshuffling it is not the same samples every epoch.
    """

    def __init__(
        self,
        lengths: Sequence[int],
        contract: LengthContract,
        batch_size: int,
        num_replicas: int,
        rank: int,
        shuffle: bool = True,
        seed: int = 0,
    ) -> None:
        super().__init__()   # Sampler(data_source) was removed after torch 2.2; it was unused before that
        if num_replicas <= 0:
            raise ValueError(f"num_replicas must be positive, got {num_replicas}")
        if not 0 <= rank < num_replicas:
            raise ValueError(f"rank must lie in [0, {num_replicas}), got {rank}")
        self.batch_size = int(batch_size)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.global_batch = self.batch_size * self.num_replicas
        self._inner = DiscreteBucketBatchSampler(
            lengths, contract, self.global_batch, shuffle, drop_last=True, seed=seed
        )
        self._epoch = 0

    def set_epoch(self, epoch: int, start_batch: int = 0) -> None:
        """Same meaning as :meth:`DiscreteBucketBatchSampler.set_epoch`; ``start_batch``
        counts **global batches**, identical on all ranks (splitting happens within a global batch)."""
        self._epoch = int(epoch)
        self._inner.set_epoch(epoch, start_batch)

    def __iter__(self) -> Iterator[list[int]]:
        lo = self.rank * self.batch_size
        hi = lo + self.batch_size
        for gb in self._inner:
            if len(gb) != self.global_batch:  # should not happen with drop_last=True
                raise RuntimeError(
                    f"global batch size should be {self.global_batch}, got {len(gb)}; "
                    "the ranks would take different numbers of steps and DDP would hang at the end of the epoch"
                )
            yield gb[lo:hi]

    def __len__(self) -> int:
        return len(self._inner)
