"""Subset of the paper's eval_event_metrics.py used by event-level TMR scoring: build_randomized_identity_batches, compute_fid, event_text_or_fallback."""

from __future__ import annotations
from typing import Any
from typing import Dict
from typing import List
from typing import Mapping
import numpy as np
import torch
from eventweaver.evaluation.event_tmr.metrics import calculate_activation_statistics
from eventweaver.evaluation.event_tmr.metrics import calculate_frechet_distance


def build_randomized_identity_batches(
    identity_keys: List[str],
    *,
    batch_size: int,
    seed: int,
    extra_unique_keys: List[str] | None = None,
) -> List[List[int]]:
    """Build seeded batches with unique identity and optional auxiliary keys.

    Args:
        identity_keys: One identity string per sample. A key may occur in several
            output batches but at most once within any one batch.
        batch_size: Maximum number of indices in a batch; must be positive.
        seed: Torch RNG seed used to shuffle sample indices before greedy placement.
        extra_unique_keys: Optional second key per sample, such as local event text,
            which must also be unique within each batch.

    Returns:
        Lists of original sample indices. Every input index occurs exactly once;
        full batches are returned before partially filled batches.

    Raises:
        ValueError: If ``batch_size`` is not positive or the optional key list has a
            different length from ``identity_keys``.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if not identity_keys:
        return []
    if extra_unique_keys is not None and len(extra_unique_keys) != len(identity_keys):
        raise ValueError("extra_unique_keys must match identity_keys length")

    generator = torch.Generator()
    generator.manual_seed(int(seed))
    sampled_indices = torch.randperm(len(identity_keys), generator=generator).tolist()

    full_batches: List[List[int]] = []
    open_batches: List[Dict[str, object]] = []
    for idx in sampled_indices:
        identity_key = str(identity_keys[idx])
        extra_key = str(extra_unique_keys[idx]) if extra_unique_keys is not None else None
        open_batches.sort(key=lambda item: len(item["indices"]), reverse=True)
        placed = False
        target_batch = None
        for batch_state in open_batches:
            if identity_key in batch_state["seen_keys"]:
                continue
            if extra_key is not None and extra_key in batch_state["seen_extra_keys"]:
                continue
            batch_state["indices"].append(int(idx))
            batch_state["seen_keys"].add(identity_key)
            if extra_key is not None:
                batch_state["seen_extra_keys"].add(extra_key)
            placed = True
            target_batch = batch_state
            break

        if not placed:
            target_batch = {
                "indices": [int(idx)],
                "seen_keys": {identity_key},
                "seen_extra_keys": ({extra_key} if extra_key is not None else set()),
            }
            open_batches.append(target_batch)

        if target_batch is not None and len(target_batch["indices"]) == batch_size:
            full_batches.append(list(target_batch["indices"]))
            open_batches.remove(target_batch)

    open_batches.sort(key=lambda item: len(item["indices"]), reverse=True)
    return full_batches + [list(b["indices"]) for b in open_batches if b["indices"]]


def event_text_or_fallback(row: Mapping[str, Any]) -> str:
    """Select the text paired with an event embedding.

    Args:
        row: Event metadata mapping.

    Returns:
        The first non-empty stripped value among ``event_text``, ``caption``, and
        ``token_caption``; otherwise an empty string.
    """
    event_text = str(row.get("event_text", "") or "").strip()
    if event_text:
        return event_text
    caption = str(row.get("caption", "") or "").strip()
    if caption:
        return caption
    return str(row.get("token_caption", "") or "").strip()


def compute_fid(motion_emb_gen: np.ndarray, motion_emb_gt: np.ndarray) -> float:
    """Compute Fréchet distance between generated and ground-truth motion embeddings.

    Args:
        motion_emb_gen: Generated motion embeddings of shape ``[N_gen, D]``.
        motion_emb_gt: Ground-truth motion embeddings of shape ``[N_gt, D]``.

    Returns:
        Scalar Fréchet distance between fitted Gaussian activation distributions.
    """
    mu_gen, cov_gen = calculate_activation_statistics(motion_emb_gen)
    mu_gt, cov_gt = calculate_activation_statistics(motion_emb_gt)
    return float(calculate_frechet_distance(mu_gen, cov_gen, mu_gt, cov_gt))
