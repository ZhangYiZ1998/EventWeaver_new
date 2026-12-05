from typing import Dict, Optional
from torch import Tensor

import torch
import torch.nn as nn
from .temos import TEMOS
from .losses import InfoNCE_with_filtering
from .metrics import all_contrastive_metrics


# x.T will be deprecated in pytorch
def transpose(x):
    return x.permute(*torch.arange(x.ndim - 1, -1, -1))


#: **total** memory budget (GiB) of the retrieval stage -- computed as "one matrix x number of copies",
#: because the copies together are what hits the memory limit, not a single matrix.
#: With 8 GiB: gallery 64 uses 1.8e-5 GiB; gallery 8192 uses 3 GiB (allowed);
#: gallery 16384 uses 12 GiB (refused); a whole val set of 58,935 items would use 155 GiB (refused).
RETRIEVAL_MATRIX_BUDGET_GIB = 8.0
#: number of same-size copies `all_contrastive_metrics` creates along the way (measured: sims / text_selfsim /
#: dists / sorted_dists / difference matrix / boolean ~ 6, and again for m2t).
RETRIEVAL_MATRIX_COPIES = 12


def _assert_retrieval_budget(gallery: int) -> None:
    """Compute the memory of the NxN matrices **before** materialising them; raise if over budget.

    With a val set of 58,935 items, one float32 similarity matrix is 12.94 GiB and the copies of one direction reach 71 GiB;
    at the memory limit the kernel thrashes instead of cleanly killing the process, which then hangs without progress.

    Making the gallery smaller only moves the cliff; **this function is the guard** --
    raising `val_retrieval_gallery` into the dangerous range is refused **before memory is allocated**,
    not halfway through a job.

    Raises:
        RuntimeError: the estimated **total** memory exceeds `RETRIEVAL_MATRIX_BUDGET_GIB`.
    """
    one = gallery * gallery * 4 / 2 ** 30            # float32
    total = one * RETRIEVAL_MATRIX_COPIES
    if total > RETRIEVAL_MATRIX_BUDGET_GIB:
        raise RuntimeError(
            f"retrieval gallery={gallery}: one NxN float32 matrix {one:.3f} GiB x about "
            f"{RETRIEVAL_MATRIX_COPIES} copies = **{total:.1f} GiB**, "
            f"over the budget of {RETRIEVAL_MATRIX_BUDGET_GIB} GiB."
            "\nAt this size the process thrashes at the memory limit instead of failing cleanly."
            "\nEither set the gallery back to 64 (the current convention) or implement chunked retrieval first.")


def get_sim_matrix(x, y):
    x_logits = torch.nn.functional.normalize(x, dim=-1)
    y_logits = torch.nn.functional.normalize(y, dim=-1)
    sim_matrix = x_logits @ transpose(y_logits)
    return sim_matrix


# Scores are between 0 and 1
def get_score_matrix(x, y):
    sim_matrix = get_sim_matrix(x, y)
    scores = sim_matrix / 2 + 0.5
    return scores


class TMR(TEMOS):
    r"""TMR: Text-to-Motion Retrieval
    Using Contrastive 3D Human Motion Synthesis
    Find more information about the model on the following website:
    https://mathis.petrovich.fr/tmr

    Args:
        motion_encoder: a module to encode the input motion features in the latent space (required).
        text_encoder: a module to encode the text embeddings in the latent space (required).
        motion_decoder: a module to decode the latent vector into motion features (required).
        vae: a boolean to make the model probabilistic (required).
        fact: a scaling factor for sampling the VAE (optional).
        sample_mean: sample the mean vector instead of random sampling (optional).
        lmd: dictionary of losses weights (optional).
        lr: learninig rate for the optimizer (optional).
        temperature: temperature of the softmax in the contrastive loss (optional).
        threshold_selfsim: threshold used to filter wrong negatives for the contrastive loss (optional).
        threshold_selfsim_metrics: threshold used to filter wrong negatives for the metrics (optional).
    """

    def __init__(
        self,
        motion_encoder: nn.Module,
        text_encoder: nn.Module,
        motion_decoder: nn.Module,
        vae: bool,
        fact: Optional[float] = None,
        sample_mean: Optional[bool] = False,
        lmd: Dict = {"recons": 1.0, "latent": 1.0e-5, "kl": 1.0e-5, "contrastive": 0.1},
        lr: float = 1e-4,
        temperature: float = 0.7,
        threshold_selfsim: float = 0.80,
        threshold_selfsim_metrics: float = 0.95,
    ) -> None:
        # Initialize module like TEMOS
        super().__init__(
            motion_encoder=motion_encoder,
            text_encoder=text_encoder,
            motion_decoder=motion_decoder,
            vae=vae,
            fact=fact,
            sample_mean=sample_mean,
            lmd=lmd,
            lr=lr,
        )

        # adding the contrastive loss
        self.contrastive_loss_fn = InfoNCE_with_filtering(
            temperature=temperature, threshold_selfsim=threshold_selfsim
        )
        self.threshold_selfsim_metrics = threshold_selfsim_metrics

        # store validation values to compute retrieval metrics
        # on the whole validation set
        self.validation_step_t_latents = []
        self.validation_step_m_latents = []
        self.validation_step_sent_emb = []

    def compute_loss(self, batch: Dict, return_all=False) -> Dict:
        text_x_dict = batch["text_x_dict"]
        motion_x_dict = batch["motion_x_dict"]

        mask = motion_x_dict["mask"]
        ref_motions = motion_x_dict["x"]

        # sentence embeddings
        sent_emb = batch["sent_emb"]

        # text -> motion
        t_motions, t_latents, t_dists = self(text_x_dict, mask=mask, return_all=True)

        # motion -> motion
        m_motions, m_latents, m_dists = self(motion_x_dict, mask=mask, return_all=True)

        # Store all losses
        losses = {}

        # Reconstructions losses
        # fmt: off
        losses["recons"] = (
            + self.reconstruction_loss_fn(t_motions, ref_motions) # text -> motion
            + self.reconstruction_loss_fn(m_motions, ref_motions) # motion -> motion
        )
        # fmt: on

        # VAE losses
        if self.vae:
            # Create a centred normal distribution to compare with
            # logvar = 0 -> std = 1
            ref_mus = torch.zeros_like(m_dists[0])
            ref_logvar = torch.zeros_like(m_dists[1])
            ref_dists = (ref_mus, ref_logvar)

            losses["kl"] = (
                self.kl_loss_fn(t_dists, m_dists)  # text_to_motion
                + self.kl_loss_fn(m_dists, t_dists)  # motion_to_text
                + self.kl_loss_fn(m_dists, ref_dists)  # motion
                + self.kl_loss_fn(t_dists, ref_dists)  # text
            )

        # Latent manifold loss
        losses["latent"] = self.latent_loss_fn(t_latents, m_latents)

        # TMR: adding the contrastive loss
        losses["contrastive"] = self.contrastive_loss_fn(t_latents, m_latents, sent_emb)

        # Weighted average of the losses
        losses["loss"] = sum(
            self.lmd[x] * val for x, val in losses.items() if x in self.lmd
        )

        # Used for the validation step
        if return_all:
            return losses, t_latents, m_latents

        return losses

    def validation_step(self, batch: Dict, batch_idx: int) -> Tensor:
        bs = len(batch["motion_x_dict"]["x"])
        losses, t_latents, m_latents = self.compute_loss(batch, return_all=True)

        # Store the latent vectors
        self.validation_step_t_latents.append(t_latents)
        self.validation_step_m_latents.append(m_latents)
        self.validation_step_sent_emb.append(batch["sent_emb"])

        for loss_name in sorted(losses):
            loss_val = losses[loss_name]
            self.log(
                f"val_{loss_name}",
                loss_val,
                on_epoch=True,
                on_step=True,
                batch_size=bs,
            )

        return losses["loss"]

    def on_validation_epoch_end(self):
        # Compute contrastive metrics on the whole batch
        t_latents = torch.cat(self.validation_step_t_latents)
        m_latents = torch.cat(self.validation_step_m_latents)
        sent_emb = torch.cat(self.validation_step_sent_emb)

        # ==== change from upstream: **in-batch retrieval with gallery 64, averaged over batches** ====
        #
        # Why: the original builds one NxN similarity matrix over the **whole val set (58,935 items)**:
        #   12.94 GiB per float32 matrix, and `all_contrastive_metrics` creates 5 more copies of that size
        #   (text_selfsim / dists / sorted_dists / difference matrix / boolean), a peak of 71 GiB for t2m alone,
        #   and m2t walks sims.T once more. The upstream TMR val set on HumanML3D has 1,460 items (1,600 times smaller N^2).
        #
        # New convention: shuffle val, **cut it into batches of 64**, retrieve **within each batch**,
        #   then average over all full batches. Two benefits:
        #   (1) peak memory drops from 12.94 GiB to 64x64x4 B = **16 KB** (N^2 no longer grows with the dataset);
        #   (2) the same order of magnitude as the small-batch protocol of the TMR paper, so the numbers are comparable.
        #
        # Metric names carry the gallery: `val_t2m/R01_g64` instead of `val_t2m/R01`.
        #   R@k with different galleries differ by orders of magnitude and must never be compared side by side;
        #   with the gallery in the name, two such rulers cannot be mixed by accident.
        #   Items of an incomplete last batch are **dropped**.
        G = int(getattr(self, "val_retrieval_gallery", 64) or 64)
        n_all = len(t_latents)
        _assert_retrieval_budget(G)
        g = torch.Generator(device="cpu").manual_seed(0)      # fixed -> the same partition in every epoch
        perm = torch.randperm(n_all, generator=g).to(t_latents.device)
        n_batches = n_all // G
        if n_batches == 0:
            raise RuntimeError(f"val has only {n_all} items, not enough for one full batch of gallery={G}")
        acc: dict[str, float] = {}
        for b in range(n_batches):
            sel = perm[b * G:(b + 1) * G]
            sim = get_sim_matrix(t_latents[sel], m_latents[sel]).cpu().numpy()
            # as the guo protocol of the upstream retrieval.py: in-batch retrieval **without emb/threshold**
            # (passing them would replace the GT by the best-scoring near-synonym, which can only raise R@1).
            m = all_contrastive_metrics(sim, rounding=None)
            for k, v in m.items():
                acc[k] = acc.get(k, 0.0) + float(v)
        contrastive_metrics = {f"{k}_g{G}": v / n_batches for k, v in acc.items()}
        contrastive_metrics[f"retrieval/n_batches_g{G}"] = float(n_batches)
        contrastive_metrics[f"retrieval/n_used_g{G}"] = float(n_batches * G)
        contrastive_metrics[f"retrieval/n_dropped_g{G}"] = float(n_all - n_batches * G)
        # ======================================================================

        for loss_name in sorted(contrastive_metrics):
            loss_val = contrastive_metrics[loss_name]
            self.log(
                f"val_{loss_name}_epoch",
                loss_val,
                on_epoch=True,
                on_step=False,
            )

        self.validation_step_t_latents.clear()
        self.validation_step_m_latents.clear()
        self.validation_step_sent_emb.clear()
