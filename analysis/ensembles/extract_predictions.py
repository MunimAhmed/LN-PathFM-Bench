"""Cache OOF and locked-test outputs of the 55 five-fold FM checkpoints (11 FMs x 5 folds).

For checkpoint (fm, fold k) we score
  * its own validation biopsies (fold k of fold_splits_5fold.json) -> out-of-fold predictions;
  * the locked 12-biopsy test (1,707 patches)                       -> final evaluation only.
Per image we save logits for four exactly label-preserving dihedral views (identity, hflip, vflip, rot90),
the head-input embedding of the identity view, and T=20 head-only MC-dropout probabilities (BatchNorm frozen).
No training, no selection. The identity test logits are checked against the saved benchmark predictions.

    python -m ensembles.extract_predictions --fm glopath --fold 1 [--limit 64]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.amp import autocast

from core.protocol import models_by_key
from core.splits import indices_for_biopsies, load_index_table
from core.trainer import build_model, resolve_transforms
from benchmark import protocol as P
from benchmark.config_build import build_config
from benchmark.fivefold import DEPTH_PATH, SPLIT_PATH, paths as ff_paths
from benchmark.paths import HDF5_PATH
from core.paths import study_dirs
from benchmark.splits import load_locked_splits

FMS = ("phikon", "uni2", "hoptimus", "virchow2", "prov_gigapath", "gpfm", "mstar", "conch",
       "midnight", "glopath", "hibou")
VIEWS = ("identity", "hflip", "vflip", "rot90")
MC_T = 20
OUT = study_dirs("ensembles")[0] / "cache"


def _views(x: torch.Tensor):
    # Normalisation is per-channel, so flips/rotations commute with the eval transform.
    return (x, torch.flip(x, dims=[3]), torch.flip(x, dims=[2]), torch.rot90(x, 1, dims=(2, 3)))


def _head(model: nn.Module) -> nn.Module:
    return model.head if hasattr(model, "head") else model.fc


@torch.no_grad()
def score(model, loader, device, use_amp, limit=0):
    head = _head(model)
    cap = {}
    h = head.register_forward_pre_hook(lambda m, inp: cap.__setitem__("z", inp[0].detach()))
    ys, logits, embs, mc = [], [], [], []
    seen = 0
    for xb, yb in loader:
        if isinstance(yb, dict):
            yb = yb["class"]
        xb = xb.to(device, non_blocking=True)
        per_view = []
        for v, xv in enumerate(_views(xb)):
            with autocast("cuda", enabled=use_amp):
                out = model(xv.contiguous())
            if isinstance(out, dict):
                out = next(iter(out.values()))
            per_view.append(out.float().cpu())
            if v == 0:
                z = cap["z"].float()
        # Head-only MC dropout on the identity embedding; BatchNorm stays in eval mode.
        drops = [m for m in head.modules() if isinstance(m, nn.Dropout)]
        for m in drops:
            m.train()
        mcp = torch.stack([torch.softmax(head(z).float(), 1)[:, 1] for _ in range(MC_T)], 0)
        for m in drops:
            m.eval()
        ys.append(torch.as_tensor(yb).cpu())
        logits.append(torch.stack(per_view, 0))
        embs.append(z.half().cpu())
        mc.append(mcp.cpu())
        seen += len(xb)
        if limit and seen >= limit:
            break
    h.remove()
    return (torch.cat(ys).numpy().astype(np.int8), torch.cat(logits, 1).numpy(),
            torch.cat(embs).numpy(), torch.cat(mc, 1).numpy())


def run(fm: str, fold: int, limit: int = 0) -> Path:
    from main_utils.datasets_utils import HDF5Dataset
    from main_utils.train_utils.dataloader_utils import create_dataloader_from_dataset

    depth = int(json.loads(DEPTH_PATH.read_text())["depths"][fm])
    _, pred_csv, ckpt = ff_paths(fm, depth, fold)
    tag = f"{fm}_fold{fold}" + (f"_smoke{limit}" if limit else "")
    dest = OUT / f"{tag}.npz"
    if dest.exists():
        print("exists", dest); return dest
    split = json.loads(SPLIT_PATH.read_text())
    fs = split["folds"][fold - 1]
    locked = load_locked_splits()
    df = load_index_table(); df["biopsy_id"] = df["biopsy_id"].astype(str)
    val_idx = np.sort(indices_for_biopsies(df, fs["val_biopsies"]).astype(np.int64))
    test_idx = np.asarray(locked["test_indices"], dtype=np.int64)
    assert not set(fs["val_biopsies"]) & set(split["test_biopsies"])
    assert not set(fs["val_biopsies"]) & set(fs["train_biopsies"])

    spec = models_by_key()[fm]
    hp = P.frozen_hp(depth)
    cfg = build_config(spec, hp, f"ens_{fm}_f{fold}", epochs=1, patience=1, seed=P.HPO_SEED)
    _, va_tf, proc, fv = resolve_transforms(spec, cfg)
    dataset = HDF5Dataset(hdf5_file=str(HDF5_PATH), indices=df["index"].to_numpy(), transform=None, processor=None,
                          for_vision=False, cache_in_memory=False, label_names=["class"])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and P.MIXED_PRECISION
    model = build_model(spec, hp, cfg, device)
    blob = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(blob["model_state_dict"] if "model_state_dict" in blob else blob, strict=True)
    model.eval()

    out = {"fm": fm, "fold": fold, "depth": depth, "checkpoint": str(ckpt), "views": list(VIEWS), "mc_T": MC_T}
    t0 = time.time()
    tab = df.set_index("index")
    for name, idx in (("val", val_idx), ("test", test_idx)):
        loader = create_dataloader_from_dataset(dataset, idx, cfg, "test", va_tf, proc, fv)
        y, lg, z, mc = score(model, loader, device, use_amp, limit)
        n = len(y)
        assert np.array_equal(y, tab.loc[idx[:n], "y"].to_numpy().astype(np.int8)), f"{name} label/order mismatch"
        out.update({f"{name}_idx": idx[:n], f"{name}_biopsy": tab.loc[idx[:n], "biopsy_id"].to_numpy().astype(str),
                    f"{name}_y": y, f"{name}_logits": lg.astype(np.float32), f"{name}_emb": z,
                    f"{name}_mc_p1": mc.astype(np.float16)})
    # Reproduction check against the benchmark's saved locked-test predictions.
    ref = pd.read_csv(pred_csv).set_index("patch_index").loc[out["test_idx"]]
    lg = out["test_logits"][0]
    p_new = np.exp(lg[:, 1]) / np.exp(lg).sum(1)
    out["repro_max_abs_prob_err"] = float(np.abs(p_new - ref["prob"].to_numpy()).max())
    out["repro_pred_mismatch"] = int(((p_new >= 0.5).astype(int) != ref["y_pred"].to_numpy()).sum())
    out["seconds"] = time.time() - t0
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, **{k: np.asarray(v) for k, v in out.items()})
    print(json.dumps({k: out[k] for k in ("fm", "fold", "repro_max_abs_prob_err", "repro_pred_mismatch", "seconds")}),
          "val", out["val_logits"].shape, "emb", out["val_emb"].shape, "peak_mem_GB",
          round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else 0)
    return dest


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fm"); ap.add_argument("--fold", type=int); ap.add_argument("--task", type=int)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.task is not None:
        a.fm, a.fold = FMS[a.task // 5], a.task % 5 + 1
    run(a.fm, a.fold, a.limit)
