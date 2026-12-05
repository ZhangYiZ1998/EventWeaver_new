"""Six-part latent space of the part-latent backbone (six-part VAE, length contract, text conditions, flow sampling).

The package **does not modify any upstream CMDM file**. Every dependency on upstream code is collected in `upstream_bridge`;
all other modules import only symbols of this package. An upstream change therefore touches one file,
and a diff separates "as in the original" from "changed by us".

Modules:
    upstream_bridge  the only contact with upstream code; exports the reused causal-convolution encoder / decoder
    part_split       141-D <-> six parts, split and merge (reads the frozen part_split_6.yaml)
    seeding          seed derivation
    six_part_vae     SixPartCausalVAE
    vae_loss         reconstruction + KL, no HumanML3D root_dim=4, no part-level TMR
    data             data assembly: length contract + discrete buckets + crop-then-convert
    text_cond        precomputed DistilBERT token embeddings -> (cond, mask)
    flow_weight      per-position flow-matching loss (reuses the upstream transport)
    flow_sampling    PartFlowSampling: FSS / pyramid sampling + CFG shared by the part-latent generators
"""

__all__ = ["__version__"]
__version__ = "0.1.0"
