"""Arm R3 of the input-resolution study: frozen-feature readout (class token vs mean of patch tokens) by input size.

For each transformer of the reduced set (common.PLAN_FROZEN) and r224 / r384 / r512 (jobs() also lists r1024,
which was not run): final-layer tokens of the pretrained encoder (no augmentation; native size, centre-cropped to a multiple of the patch size; CONCH's
r224 input is the benchmark's 448 upsampling), saved as the class token and the mean of the
patch tokens (register tokens excluded). Classifier: the few-shot full-linear logistic
regression (L2-normalized features, class-balanced, C = 1) per development fold; the
validation and held-out biopsies are only scored.

    python -m resolution.readout extract --index N     (GPU; N over jobs())
    python -m resolution.readout classify               (CPU; every extracted table)
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from resolution import common as C

log = logging.getLogger("resolution.readout")
VARIANTS = ("r224",) + C.SIZES
EMB = C.OUT / "readout/embeddings"
RES = C.OUT / "readout/results"


def jobs():
    return [(m, v) for v in VARIANTS for m in C.PLAN_FROZEN]


def tokens(model, key: str, x: torch.Tensor):
    """(class token, mean of patch tokens) from the final encoder layer."""
    vits = C._timm_vits(model)
    if vits:
        vit = vits[0][1]
        t = vit.forward_features(x)
        prefix = int(vit.num_prefix_tokens)
        cls = t[:, 0] if getattr(vit, "cls_token", None) is not None else None
    else:
        out = model.backbone(pixel_values=x)
        t = out.last_hidden_state
        prefix = 1 + int(getattr(model.backbone.config, "num_register_tokens", 0) or 0)
        cls = t[:, 0]
    return cls, t[:, prefix:].mean(1)


@torch.no_grad()
def extract(index: int) -> Path:
    import core.trainer as T
    import benchmark.config_build as CB
    from core.protocol import models_by_key
    from core.splits import load_index_table
    from benchmark import protocol as P
    from main_utils.datasets_utils import HDF5Dataset
    from main_utils.train_utils.dataloader_utils import create_dataloader_from_dataset

    m, v = jobs()[index]
    out = EMB / f"{m}_{v}.npz"
    if out.exists():
        return out
    spec = models_by_key()[m]
    hp = P.frozen_hp(0)
    P.NUM_WORKERS = 4
    cfg = CB.build_config(spec, hp, f"res_R3_{m}_{v}", 1, 1, 42, hdf5_path=C.variant_path(v))
    torch.manual_seed(42)
    model = T.build_model(spec, hp, cfg, torch.device("cpu"))
    patch = C.patch_size(model, False)
    native = C.variant_size(v)
    crop = 448 if (m == "conch" and v == "r224") else C.crop_size(native, patch)
    info = C.set_resolution(model, crop, False)
    dev = torch.device("cuda")
    model = model.to(dev).eval()
    _, tf_val = C.build_transforms(cfg, native, crop)
    df = load_index_table(); df["biopsy_id"] = df["biopsy_id"].astype(str)
    idx = df["index"].to_numpy()
    ds = HDF5Dataset(hdf5_file=str(C.variant_path(v)), indices=idx, transform=None, processor=None,
                     for_vision=False, cache_in_memory=False, label_names=["class"])
    cfg.training.batch_size = 32 if native <= 512 else 8
    loader = create_dataloader_from_dataset(ds, idx, cfg, "test", tf_val, None, False)
    cls_all, mean_all = [], []
    for xb, _ in loader:
        with torch.autocast("cuda"):
            c, mp = tokens(model, m, xb.to(dev, non_blocking=True))
        cls_all.append(c.float().cpu().numpy().astype(np.float16) if c is not None else None)
        mean_all.append(mp.float().cpu().numpy().astype(np.float16))
    EMB.mkdir(parents=True, exist_ok=True)
    np.savez(out, index=idx, y=df["y"].to_numpy(), biopsy_id=df["biopsy_id"].to_numpy(),
             cls=np.concatenate(cls_all) if cls_all[0] is not None else np.zeros((len(idx), 0), np.float16),
             mean_patch=np.concatenate(mean_all), crop=crop, resolution=json.dumps(info))
    log.info("R3 %s %s -> %s", m, v, out)
    return out


def classify() -> None:
    from core.metrics import classification_metrics
    from core.splits import indices_for_biopsies, load_index_table
    from benchmark.splits import load_locked_splits
    from fewshot.classify import logreg_logits

    df = load_index_table(); df["biopsy_id"] = df["biopsy_id"].astype(str)
    locked = load_locked_splits()
    test_idx = np.asarray(locked["test_indices"], dtype=np.int64)
    RES.mkdir(parents=True, exist_ok=True)
    for m, v in jobs():
        f = EMB / f"{m}_{v}.npz"
        out = RES / f"{m}_{v}.json"
        if not f.exists() or out.exists():
            continue
        z = np.load(f, allow_pickle=True)
        pos = {int(i): k for k, i in enumerate(z["index"])}
        rec = {"model": m, "variant": v, "crop": int(z["crop"]), "folds": []}
        for k, inner in enumerate(locked["inner_folds"], start=1):
            if k != C.best_fold(m):          # best development fold only
                continue
            tr = indices_for_biopsies(df, inner["train_biopsies"]); va = indices_for_biopsies(df, inner["val_biopsies"])
            row = {"fold": k}
            for readout in ("cls", "mean_patch"):
                X = z[readout].astype(np.float32)
                if X.shape[1] == 0:
                    continue
                g = lambda ii: (X[[pos[int(i)] for i in ii]], z["y"][[pos[int(i)] for i in ii]].astype(int))
                xtr, ytr = g(tr); xva, yva = g(va); xte, yte = g(test_idx)
                lg = logreg_logits(xtr, ytr, np.concatenate([xva, xte]))
                row[readout] = {"validation": classification_metrics(yva, lg[:len(yva)], threshold=0.5),
                                "test": classification_metrics(yte, lg[len(yva):], threshold=0.5)}
            rec["folds"].append(row)
        out.write_text(json.dumps(rec, indent=2, default=float))
        print(m, v, {r: round(float(np.mean([x[r]["test"]["ba"] for x in rec["folds"] if r in x])), 4)
                     for r in ("cls", "mean_patch") if r in rec["folds"][0]})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract"); e.add_argument("--index", type=int, required=True)
    sub.add_parser("classify")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if a.cmd == "extract":
        print(extract(a.index))
    else:
        classify()


if __name__ == "__main__":
    main()
