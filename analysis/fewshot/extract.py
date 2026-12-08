"""Frozen backbone features for every patch. GPU step; run once per model."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
from torch.amp import autocast

from core.protocol import models_by_key
from core.splits import load_index_table
from core.trainer import build_model, resolve_transforms
from main_utils.datasets_utils import HDF5Dataset
from main_utils.train_utils.dataloader_utils import create_dataloader_from_dataset

from . import protocol as P
from .config_build import build_config
from .paths import HDF5_PATH, embedding_path, ensure_dirs

logger = logging.getLogger("fewshot")


def _as_tensor(x):
    if isinstance(x, dict):
        if "pixel_values" in x:
            return x["pixel_values"]
        for k in ("inputs", "x", "image", "images"):
            if k in x:
                return x[k]
        raise KeyError("No image tensor in batch dict")
    return x


def encode_features(model: torch.nn.Module, xb, model_key: str) -> torch.Tensor:
    """Match each wrapper's training-time pooling (not the classification head)."""
    xb = _as_tensor(xb)
    key = model_key.lower()
    if key == "conch":
        return model.backbone.encode_image(xb, proj_contrast=False, normalize=False)
    if key == "virchow2":
        tokens = model.backbone(xb)
        cls_token = tokens[:, 0]
        patches = tokens[:, 5:].mean(dim=1)
        return torch.cat([cls_token, patches], dim=-1)
    if key == "phikon":
        out = model.backbone(pixel_values=xb)
        return out.last_hidden_state[:, 0, :]
    if hasattr(model, "backbone"):
        feat = model.backbone(xb)
        if hasattr(feat, "last_hidden_state"):
            feat = feat.last_hidden_state
        if isinstance(feat, (tuple, list)):
            feat = feat[0]
        if feat.dim() == 3:
            feat = feat[:, 0, :]
        return feat
    if hasattr(model, "base"):
        feat = model.base(xb)
        if feat.dim() > 2:
            feat = torch.flatten(feat, 1)
        return feat
    raise RuntimeError(f"No backbone/base on {type(model)}")


@torch.no_grad()
def extract_embeddings(model_key: str) -> Any:
    ensure_dirs()
    out = embedding_path(model_key)
    if out.exists():
        logger.info("Skip extract %s: %s", model_key, out)
        return out

    spec = models_by_key()[model_key]
    cfg = build_config(spec, run_name=f"fewshot_{model_key}_extract")
    df = load_index_table()
    df["biopsy_id"] = df["biopsy_id"].astype(str)
    indices = df["index"].to_numpy()

    dataset = HDF5Dataset(
        hdf5_file=str(HDF5_PATH),
        indices=indices,
        transform=None,
        processor=None,
        for_vision=False,
        cache_in_memory=P.CACHE_IN_MEMORY,
        label_names=["class"],
    )
    _, transform_val, processor, for_vision = resolve_transforms(spec, cfg)
    loader = create_dataloader_from_dataset(
        dataset, indices, cfg, "test", transform_val, processor, for_vision,
    )
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    hp = P.frozen_hp()
    model = build_model(spec, hp, cfg, device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    feats, ys, idxs = [], [], []
    use_amp = P.MIXED_PRECISION and device.type == "cuda"
    n_done = 0
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        if isinstance(yb, dict):
            yb = yb["class"]
        with autocast("cuda", enabled=use_amp):
            f = encode_features(model, xb, model_key)
        feats.append(f.float().cpu())
        ys.append(yb.cpu() if torch.is_tensor(yb) else torch.as_tensor(yb))
        n_done += int(f.shape[0])
        if n_done == int(f.shape[0]) or n_done % 1024 < int(f.shape[0]):
            logger.info("Extract %s: %d/%d", model_key, n_done, len(indices))

    embeddings = torch.cat(feats).numpy().astype(np.float32)
    y = torch.cat(ys).numpy().astype(np.int64)
    if embeddings.shape[0] != len(indices):
        raise RuntimeError(
            f"{model_key}: got {embeddings.shape[0]} embeddings for {len(indices)} patches"
        )
    np.savez_compressed(
        out,
        embeddings=embeddings,
        y=y,
        index=indices.astype(np.int64),
        biopsy_id=df["biopsy_id"].to_numpy(),
        model_key=np.array(model_key),
    )
    logger.info("Wrote %s shape=%s", out, embeddings.shape)
    del model, dataset
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out
