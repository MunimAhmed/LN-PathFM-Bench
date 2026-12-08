"""Arm RN of the input-resolution study: EfficientNet-B5 with its native CNN recipe at 224 / 384 / 512 px.

The paper's CNN rows (Table 3) use the native recipe (configs/FMs/grouped/efficientnet_b5_grouped.yaml:
Adam 1e-4 on all parameters, ReduceLROnPlateau, 'basic' augmentation, batch 32, <=100 epochs,
early stopping on validation loss, 5 biopsy-grouped folds of the 66 development biopsies, the
same 12 held-out biopsies). The shared transformer recipe used for the CNN in R2 handicaps it
(layer-wise LR decay 0.85 over 39 blocks), so this arm re-trains the CNN with its own recipe;
only the image file and input size change.

    python -m resolution.native_cnn configs        # write the r384 / r512 configs
    (train)  src/train.py --config configs/FMs/grouped/efficientnet_b5_grouped_r{384,512}.yaml
    python -m resolution.native_cnn evaluate       # deterministic val + held-out predictions, all folds

224 px = the CNN baseline run (checkpoints/default_config_efficientnet_b5_grouped). Every size is
scored the same way (model.eval(), no MC dropout) so the comparison is paired and deterministic.
Best fold = highest validation BA at 224 px (ties -> lower fold), as in the rest of the study.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from resolution import common as C

BASE_CFG = C.ROOT / "configs/FMs/grouped/efficientnet_b5_grouped.yaml"
RUN = "default_config_efficientnet_b5_grouped"
SIZES = {"r224": 224, "r384": 384, "r512": 512}
ARM = "RN"          # native-recipe CNN arm


def cfg_path(v: str) -> Path:
    return BASE_CFG if v == "r224" else BASE_CFG.with_name(f"efficientnet_b5_grouped_{v}.yaml")


def run_name(v: str) -> str:
    return RUN if v == "r224" else f"{RUN}_{v}"


def write_configs() -> None:
    raw = yaml.safe_load(BASE_CFG.read_text())
    for v in ("r384", "r512"):
        r = json.loads(json.dumps(raw))
        r["paths"]["run_name"] = run_name(v)
        r["paths"]["output_path_model"] = run_name(v)
        r["paths"]["output_path_dict"] = f"default_config_training_dict_efficientnet_b5_grouped_{v}"
        r["paths"]["hdf5_path"] = str(C.variant_path(v))
        r["model"]["input_size"] = SIZES[v]
        cfg_path(v).write_text("# native CNN recipe; only the image file and input size changed\n"
                               + yaml.safe_dump(r, sort_keys=False))
        print(cfg_path(v))


def folds_for(config):
    """(train_val_idx, test_idx, [(train_idx, val_idx) per fold]) exactly as src/train.py builds them."""
    from sklearn.model_selection import StratifiedGroupKFold
    import h5py
    from main_utils.train_utils import load_hdf5_data
    from main_utils.train_utils.split_data import split_data
    d = load_hdf5_data(config)
    all_indices, all_labels, all_wsis, all_biopsy_ids, _, all_stains_compressed = d[:6]
    tv_idx, tv_lbl, test_idx, _, _ = split_data(all_indices, all_labels, all_wsis, all_biopsy_ids,
                                               all_stains_compressed, config)
    with h5py.File(config.paths.hdf5_path, "r") as f:
        groups = f["meta"]["biopsy_id"][:][np.asarray(tv_idx)]
    skf = StratifiedGroupKFold(n_splits=int(config.training.folds), shuffle=True, random_state=config.training.seed)
    splits = [(np.asarray(tv_idx)[a], np.asarray(tv_idx)[b]) for a, b in skf.split(tv_idx, tv_lbl, groups)]
    return np.asarray(tv_idx), np.asarray(test_idx), splits


@torch.no_grad()
def evaluate() -> None:
    import core.trainer as T
    from adaptation.run_adaptation import heldout_metrics
    from core.metrics import classification_metrics
    from main_utils.config import load_config
    from main_utils.datasets_utils import HDF5Dataset
    from main_utils.models_utils import get_bayesian_model
    from main_utils.train_utils import setup_transforms_and_processor
    from main_utils.train_utils.dataloader_utils import create_dataloader_from_dataset

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref_split = None
    for v in SIZES:
        config = load_config(str(cfg_path(v)))
        ckdir = C.ROOT / "checkpoints" / run_name(v)
        if not ckdir.exists():
            print("missing", ckdir); continue
        tv_idx, test_idx, splits = folds_for(config)
        sig = (tuple(test_idx[:20]), tuple(tuple(s[1][:20]) for s in splits))
        ref_split = ref_split or sig
        assert sig == ref_split, f"{v}: folds differ from r224"
        _, tf_val, proc, fv = setup_transforms_and_processor(config)
        n = len(tv_idx) + len(test_idx)
        ds = HDF5Dataset(hdf5_file=str(C.ROOT / config.paths.hdf5_path), indices=np.arange(9674), transform=None,
                         processor=None, for_vision=False, cache_in_memory=False, label_names=["class"])
        import h5py
        with h5py.File(C.ROOT / config.paths.hdf5_path, "r") as f:
            bid = f["meta"]["biopsy_id"][:]; y_all = f["labels"]["class"][:]
        for k, (tr, va) in enumerate(splits, start=1):
            out = C.OUT / "runs" / ARM / "efficientnet_b5" / f"{v}_fold{k}.json"
            if out.exists():
                continue
            ck = ckdir / f"{config.paths.output_path_model}_fold{k}.pth"
            if not ck.exists():
                print("missing", ck); continue
            model = get_bayesian_model(model_name=config.model.name, heads={config.model.label: 2},
                                       input_size=config.model.input_size, use_checkpointing=False,
                                       dropout_p=config.model.dropout_p, device=dev, hf_model_id=None,
                                       fine_tune_last_n_blocks=0)
            model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False), strict=True)
            model = model.to(dev).eval()
            res = {}
            for split, idx in (("validation", va), ("test", test_idx)):
                ld = create_dataloader_from_dataset(ds, np.asarray(idx), config, "test", tf_val, proc, fv)
                yy, lg = T.collect_logits(model, ld, dev, use_amp=dev.type == "cuda")
                assert np.array_equal(yy, y_all[np.asarray(idx)]), "label order mismatch"
                res[split] = (np.asarray(idx), yy, lg)
            rows = []
            for split, (idx, yy, lg) in res.items():
                e = np.exp(lg - lg.max(1, keepdims=True)); p = e[:, 1] / e.sum(1)
                rows.append(pd.DataFrame({"arm": ARM, "model_key": "efficientnet_b5", "variant": v, "fold": k,
                                          "split": split, "patch_index": idx, "biopsy_id": bid[idx].astype(str),
                                          "y_true": yy, "logit0": lg[:, 0], "logit1": lg[:, 1], "prob": p,
                                          "y_pred": (p >= 0.5).astype(int)}))
            pred = C.OUT / "predictions" / ARM / "efficientnet_b5" / f"{v}_fold{k}.csv.gz"
            pred.parent.mkdir(parents=True, exist_ok=True); out.parent.mkdir(parents=True, exist_ok=True)
            pd.concat(rows).to_csv(pred, index=False)
            val = classification_metrics(res["validation"][1], res["validation"][2], threshold=0.5)
            test = heldout_metrics(res["test"][1], res["test"][2])
            out.write_text(json.dumps({
                "protocol": "resolution RN: native CNN recipe (src/train.py), deterministic evaluation",
                "arm": ARM, "model": "efficientnet_b5", "variant": v, "fold": k, "input_size": SIZES[v],
                "config": str(cfg_path(v)), "checkpoint": str(ck), "n_val": int(len(va)), "n_test": int(len(test_idx)),
                "validation": {a: float(b) for a, b in val.items()}, "test": test,
                "test_used_for_selection": False}, indent=2, default=float))
            print(v, k, "val BA %.4f test BA %.4f" % (val["ba"], test["ba"]))
            del model; torch.cuda.empty_cache()
    best = best_fold()
    print("best fold (224 validation BA):", best)


def best_fold() -> int | None:
    recs = []
    for k in range(1, 6):
        f = C.OUT / "runs" / ARM / "efficientnet_b5" / f"r224_fold{k}.json"
        if f.exists():
            recs.append((round(json.loads(f.read_text())["validation"]["ba"], 12), -k))
    return -max(recs)[1] if recs else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["configs", "evaluate", "best"])
    a = ap.parse_args()
    if a.cmd == "configs":
        write_configs()
    elif a.cmd == "evaluate":
        evaluate()
    else:
        print(best_fold())


if __name__ == "__main__":
    main()
