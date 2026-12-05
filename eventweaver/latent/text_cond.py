"""Turn precomputed DistilBERT token embeddings into the text condition of the DiT.

The upstream CMDM keeps a frozen DistilBERT inside the model and tokenizes + runs it at every step.
Here the fp32 token embeddings are precomputed once (scripts/build_text_cache.py) and read from the cache,
which saves 66 M frozen parameters per GPU and the BERT forward of every step,
and makes "the text the generator sees" and "the text the evaluators see" come from the same values.

Cache layout (written by scripts/build_text_cache.py)::

    distilbert-base-uncased.npy         [total tokens, 768] float32   tokens of all texts, concatenated
    distilbert-base-uncased_slice.npy   [N, 2]              int64     [start, end) of each text
    distilbert-base-uncased_index.json  {text: row}                   row = index among the sorted unique texts

Same semantics as upstream: the cached tokens **include ``[CLS]`` / ``[SEP]``**, the length is
``len(tokenizer(text)["input_ids"])`` (truncation, max_length=64),
the same convention as ``last_hidden_state`` + ``attention_mask`` returned by the upstream ``BERT.forward``.

**The unconditional branch needs no separate empty-string embedding**: the upstream CFG "zeroes the whole cond and keeps the original length mask"
(``DiT.mask_cond``); this semantics is kept unchanged, see ``BModel.forward_step`` in eventweaver/backbones/part_latent/model.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final, Sequence

import numpy as np
import torch

from eventweaver import paths as _paths

#: default cache location (absolute path; the working directory is not relied upon).
DEFAULT_CACHE_DIR: Final[Path] = (
    _paths.data_root() / "inputs" / "long_text_cache" / "token_embeddings"
)

#: model id of the cache, also the file name prefix.
DEFAULT_MODEL: Final[str] = "distilbert-base-uncased"

#: DistilBERT hidden width.
TEXT_DIM: Final[int] = 768

__all__ = ["DEFAULT_CACHE_DIR", "DEFAULT_MODEL", "TEXT_DIM", "TextConditionCache"]


class TextConditionCache:
    """Read token embeddings on demand and produce ``(cond, mask)``.

    Args:
        cache_dir: token embedding directory. Default :data:`DEFAULT_CACHE_DIR`.
        model: file name prefix. Default :data:`DEFAULT_MODEL`.
        load_index: whether to load the ``{text: row}`` index. Can be ``False`` when only rows are used,
            saving resident memory and start-up time.

    Note:
        The large array is opened with ``mmap_mode="r"`` and **does not become resident**; the page cache is managed by the kernel.
        Several DataLoader workers each holding the same read-only memmap is safe.
    """

    def __init__(
        self,
        cache_dir: Path | str | None = None,
        model: str = DEFAULT_MODEL,
        *,
        load_index: bool = True,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
        self.model = model
        emb_path = self.cache_dir / f"{model}.npy"
        slice_path = self.cache_dir / f"{model}_slice.npy"
        for p in (emb_path, slice_path):
            if not p.is_file():
                raise FileNotFoundError(f"text embedding cache lacks a file: {p}")

        self.emb = np.load(emb_path, mmap_mode="r")
        self.slices = np.load(slice_path)  # small, loaded into memory
        if self.emb.ndim != 2 or self.emb.shape[1] != TEXT_DIM:
            raise ValueError(f"expected embeddings [N, {TEXT_DIM}], got {self.emb.shape}")
        if self.slices.ndim != 2 or self.slices.shape[1] != 2:
            raise ValueError(f"expected slices [N, 2], got {self.slices.shape}")

        self._index: dict[str, int] | None = None
        if load_index:
            idx_path = self.cache_dir / f"{model}_index.json"
            if not idx_path.is_file():
                raise FileNotFoundError(f"text index lacks a file: {idx_path}")
            self._index = json.loads(idx_path.read_text(encoding="utf-8"))

    def __len__(self) -> int:
        return int(self.slices.shape[0])

    @property
    def max_tokens(self) -> int:
        """Longest token sequence in the cache (including ``[CLS]`` / ``[SEP]``)."""
        return int((self.slices[:, 1] - self.slices[:, 0]).max())

    def rows_for(self, texts: Sequence[str]) -> list[int]:
        """Map texts to cache rows.

        Raises:
            RuntimeError: constructed with ``load_index=False``.
            KeyError: a text is not in the cache -- **a hard error**: data source and cache differ,
                and skipping silently would give some samples someone else's condition.
        """
        if self._index is None:
            raise RuntimeError("constructed with load_index=False; cannot look up rows by text")
        missing = [t for t in texts if t not in self._index]
        if missing:
            raise KeyError(
                f"{len(missing)} texts are not in the cache, first: {missing[0]!r}. "
                "The cache must be built from the same texts as the data; "
                "a missing text means the text field or the data source differs."
            )
        return [self._index[t] for t in texts]

    def rows_for_array(self, texts: Sequence[str]) -> np.ndarray:
        """Array version of :meth:`rows_for`, for building a ``sample -> row`` table once.

        The table is built once in the **main process**; DataLoader workers get only this int32 table
        instead of each holding the index dict (16 workers = 16 copies).
        """
        return np.asarray(self.rows_for(texts), dtype=np.int32)

    def emb_row(self, row: int) -> np.ndarray:
        """Token embeddings of one text ``[n_tok, 768]``, **copied out of the memmap**.

        The single-item version of the gather loop of :meth:`encode_rows`. It exists so that
        DataLoader workers can fetch per sample -- disk reads then happen in the workers, hidden by prefetching,
        instead of blocking the GPU in the middle of the training loop (measured: reading in the main process took 0.87 s/step,
        46.3% of a step).

        The return value must be a copy: a memmap slice is not guaranteed valid when passed back across processes.
        """
        n = int(self.slices.shape[0])
        if not 0 <= int(row) < n:
            raise IndexError(f"row {row} out of range (cache has {n} rows)")
        a, b = int(self.slices[row, 0]), int(self.slices[row, 1])
        return np.array(self.emb[a:b], dtype=np.float32)

    @staticmethod
    def pad_rows(embs: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Right-pad several ``[n_tok, 768]`` into ``(cond [B, Lc, 768], mask [B, Lc])``.

        **Must match the padding of :meth:`encode_rows` exactly** (``lc = batch maximum``, zero fill,
        mask ``arange(lc) < len``); otherwise moving the gather into the workers would not be
        an equivalent rewrite. The two paths were compared value by value when this was written.
        """
        lens = [int(e.shape[0]) for e in embs]
        lc = max(lens)
        cond = np.zeros((len(embs), lc, TEXT_DIM), dtype=np.float32)
        for i, (e, ln) in enumerate(zip(embs, lens)):
            cond[i, :ln] = e
        mask = np.arange(lc)[None, :] < np.asarray(lens)[:, None]
        return cond, mask

    def encode_rows(
        self,
        rows: Sequence[int],
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        max_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Text conditions for a batch of rows.

        Args:
            rows: cache rows.
            device / dtype: placement and precision of the outputs.
            max_len: length to right-pad to. ``None`` = batch maximum.

        Returns:
            ``(cond, mask)``: ``cond`` is ``[B, Lc, 768]`` with zeros at padding;
            ``mask`` is ``[B, Lc]`` bool, ``True`` where there is a token
            (same meaning as the upstream ``attention_mask``).
        """
        if len(rows) == 0:
            raise ValueError("rows must not be empty")
        n = int(self.slices.shape[0])
        bad = [r for r in rows if not 0 <= int(r) < n]
        if bad:
            raise IndexError(f"row out of range (cache has {n} rows), first invalid value {bad[0]}")

        spans = [(int(self.slices[r, 0]), int(self.slices[r, 1])) for r in rows]
        lens = [b - a for a, b in spans]
        lc = max(lens) if max_len is None else int(max_len)
        if lc < max(lens):
            raise ValueError(f"max_len={lc} is smaller than the longest text in the batch {max(lens)}; the condition would be truncated")

        cond = np.zeros((len(rows), lc, TEXT_DIM), dtype=np.float32)
        for i, ((a, b), ln) in enumerate(zip(spans, lens)):
            cond[i, :ln] = self.emb[a:b]
        mask = np.arange(lc)[None, :] < np.asarray(lens)[:, None]
        return (
            torch.from_numpy(cond).to(device=device, dtype=dtype),
            torch.from_numpy(mask).to(device=device),
        )

    def encode(
        self,
        texts: Sequence[str],
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        max_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convenience combination of :meth:`rows_for` + :meth:`encode_rows`."""
        return self.encode_rows(self.rows_for(texts), device=device, dtype=dtype, max_len=max_len)
