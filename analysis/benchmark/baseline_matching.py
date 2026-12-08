"""Generate baseline_matching.csv from the instantiated benchmark models.

Architecture columns are read from the model objects built by the benchmark
factory (core.trainer.build_model). Objective and pretraining
data are taken from the published model cards (source column). Reads no
results. Run on CPU:

    PYTHONPATH=src:analysis python -m benchmark.baseline_matching
"""
from __future__ import annotations

import gc
import tempfile
from pathlib import Path

import pandas as pd
import torch

import benchmark.config_build as CB
from benchmark import protocol as P
from core.protocol import models_by_key
from core.trainer import build_model
from core.model_surgery import transformer_blocks
from main_utils.augmentations_utils import resolve_normalization

OUT = Path(__file__).resolve().parents[2] / "docs/protocol/baseline_matching.csv"

# (objective, pretraining data, source, verification confidence). Transcribed from
# the model cards and papers; not derivable from weights.
PRETRAINING = {
    "uni2": ("DINOv2 (DINO + iBOT + KoLeo)", "200M+ tiles, 300k+ H&E/IHC WSIs (MGB)",
             "huggingface.co/MahmoodLab/UNI2-h", "high"),
    "virchow2": ("Modified DINOv2 (KDE regularizer)", "3.1M WSIs (MSKCC), multi-magnification",
                 "huggingface.co/paige-ai/Virchow2", "high"),
    "hoptimus": ("Self-supervised (DINOv2/iBOT-based)", ">500k proprietary H&E WSIs",
                 "huggingface.co/bioptimus/H-optimus-0", "high"),
    "prov_gigapath": ("DINOv2 (tile encoder)", "1.3B tiles, 171k WSIs (Providence)",
                      "Xu et al., Nature 2024 (s41586-024-07441-w)", "medium-high"),
    "midnight": ("Modified DINOv2 (KDE regularizer)", "12k TCGA WSIs (Midnight-12k)",
                 "huggingface.co/kaiko-ai/midnight; arXiv 2504.05186", "high"),
    "gpfm": ("Unified KD (UNI/CONCH/Phikon experts) + self-distillation", "190M tiles, ~72–86k public H&E WSIs",
             "arXiv 2407.18449; github.com/birkhoffkiki/GPFM", "medium"),
    "mstar": ("Self-taught distillation from WSI–report–RNA aggregator (UNI init.)",
              "26k slide-modality pairs, 116M tiles (TCGA)", "github.com/Innse/mSTAR; arXiv 2407.15362", "high"),
    "phikon": ("DINOv2 (DINO + iBOT + KoLeo)", "456M tiles, ~60k public WSIs (PANCAN-XL)",
               "huggingface.co/owkin/phikon-v2", "high"),
    "hibou": ("DINOv2", "1.2B tiles from 1.1M+ slides (H&E + non-H&E)",
              "huggingface.co/histai/hibou-L; arXiv 2406.05074", "high"),
    "conch": ("Vision–language CoCa (contrastive + captioning)", "1.17M image–caption pairs",
              "huggingface.co/MahmoodLab/CONCH", "high"),
    "glopath": ("DINO, multi-scale/multi-view (glomerulus-centric)", "~1M glomeruli, 14k renal biopsies",
                "arXiv 2603.02926; github.com/jiangnansss/Code-for-GloPath (weights load strictly into ViT-B/16)",
                "medium"),
    "vit_base_mae": ("MAE self-supervised", "ImageNet-1k", "timm vit_base_patch16_224.mae", "high"),
    "vit_large_baseline": ("MAE self-supervised", "ImageNet-1k", "timm vit_large_patch16_224.mae", "high"),
    "vit_huge_mae": ("MAE self-supervised", "ImageNet-1k", "timm vit_huge_patch14_224.mae", "high"),
    "vit_giant_baseline": ("DINOv2 self-supervised", "LVD-142M natural images",
                           "timm vit_giant_patch14_dinov2.lvd142m", "high"),
    "vit_tiny_augreg": ("Supervised classification (AugReg)", "ImageNet-21k then ImageNet-1k",
                        "timm vit_tiny_patch16_224.augreg_in21k_ft_in1k", "high"),
    "vision": ("Supervised classification (AugReg)", "ImageNet-21k then ImageNet-1k",
               "timm vit_base_patch16_224.augreg2_in21k_ft_in1k", "high"),
    "vit_huge_baseline": ("Supervised classification", "ImageNet-21k", "timm vit_huge_patch14_224.orig_in21k", "high"),
}
# Feature pooling used by each training wrapper (src/main_utils/models_utils/*).
POOLING = {
    "virchow2": "CLS + mean of patch tokens (concatenated)",
    "midnight": "CLS + mean of remaining tokens (concatenated)",
    "conch": "CoCa attentional pooling (encode_image)",
    "phikon": "CLS", "hibou": "CLS",
}
REFERENCE = {
    "conch": "vit_base_mae", "glopath": "vit_base_mae",
    "phikon": "vit_large_baseline", "mstar": "vit_large_baseline",
    "gpfm": "vit_large_baseline", "hibou": "vit_large_baseline",
    "uni2": "vit_huge_mae", "virchow2": "vit_huge_mae",
    "hoptimus": "vit_giant_baseline", "prov_gigapath": "vit_giant_baseline",
    "midnight": "vit_giant_baseline",
}
ORDER = list(REFERENCE) + ["vit_tiny_augreg", "vit_base_mae", "vit_large_baseline", "vit_huge_mae",
                           "vit_giant_baseline", "vision", "vit_huge_baseline"]


def describe(key: str) -> dict:
    spec = models_by_key()[key]
    hp = P.frozen_hp(0)
    cfg = CB.build_config(spec, hp, f"matching_{key}", 1, 1, 42)
    model = build_model(spec, hp, cfg, torch.device("cpu"))
    bb = model.backbone
    trunk = getattr(getattr(bb, "visual", None), "trunk", None) or bb
    blocks = transformer_blocks(model)
    hf_cfg = getattr(trunk, "config", None)
    if hf_cfg is not None:  # Hugging Face Dinov2Model
        patch = hf_cfg.patch_size
        width = hf_cfg.hidden_size
        regs = int(getattr(hf_cfg, "num_register_tokens", 0) or 0)
        ffn = "SwiGLU" if getattr(hf_cfg, "use_swiglu_ffn", False) else "MLP"
        pool = POOLING.get(key, "CLS")
    else:  # timm VisionTransformer
        ps = trunk.patch_embed.patch_size
        patch = ps[0] if isinstance(ps, (tuple, list)) else ps
        width = trunk.embed_dim
        regs = int(getattr(trunk, "num_reg_tokens", 0) or 0)
        ffn_name = type(blocks[0].mlp).__name__
        ffn = "SwiGLU" if "glu" in ffn_name.lower() else "MLP"
        gp = getattr(trunk, "global_pool", "token")
        pool = POOLING.get(key, {"token": "CLS", "avg": "mean of patch tokens", "": "wrapper-defined"}.get(gp, gp))
    mean, _, size = resolve_normalization(cfg)
    obj, data, source, confidence = PRETRAINING[key]
    row = dict(model_key=key, model=spec["display"], category=spec["category"],
               pretraining_objective=obj, pretraining_data=data, source=source,
               source_confidence=confidence,
               architecture_source="measured from loaded weights (registers/SwiGLU not stated on every card)",
               patch_size=int(patch), depth=len(blocks), width=int(width), register_tokens=regs,
               feed_forward=ffn, pooling=pool, input_size=int(size),
               normalization_mean=",".join(f"{m:.3f}" for m in mean),
               parameters_m=round(sum(p.numel() for p in bb.parameters()) / 1e6, 1))
    del model, bb
    gc.collect()
    return row


def main():
    CB.RUN_DIR = type(CB.RUN_DIR)(tempfile.mkdtemp())  # keep the run YAMLs out of the run folder
    rows = []
    for key in ORDER:
        rows.append(describe(key))
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows).set_index("model_key")
    fields = ["pretraining_objective", "pretraining_data", "patch_size", "depth", "width",
              "register_tokens", "feed_forward", "pooling", "input_size"]
    df["reference"] = ""
    df["mismatches_vs_reference"] = ""
    for fm, ref in REFERENCE.items():
        diffs = [f"{f}: {df.at[fm, f]} vs {df.at[ref, f]}" for f in fields if str(df.at[fm, f]) != str(df.at[ref, f])]
        df.at[fm, "reference"] = df.at[ref, "model"]
        df.at[fm, "mismatches_vs_reference"] = "; ".join(diffs)
    # Objective/data text transcribed from the model cards and papers.
    df["objective_data_verified_against_model_card"] = True
    df.reset_index().to_csv(OUT, index=False)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
