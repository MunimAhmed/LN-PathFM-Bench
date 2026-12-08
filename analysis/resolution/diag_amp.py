"""Does fp16 mixed precision skip optimizer steps for a model at an input size? (sets RES_PRECISION)

Reproduces the R2 set-up (fold 1, same model, depth, transforms, micro-batch and chunk) on real
training images and runs N optimizer steps (effective batch 128) with
  (a) the recipe's fp16 autocast + GradScaler: logs the loss scale, whether the step was
      skipped (non-finite gradients) and the gradient norm;
  (b) the same steps in fp32 (no autocast): logs the gradient norm.
No result of the study is produced or changed.

    python -m resolution.diag_amp --model virchow2 --variant r1024 --steps 12
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from resolution import common as C
from resolution import run_res as RR


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--variant", default="r1024")
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--modes", nargs="*", default=["fp16", "fp32"])
    a = ap.parse_args()
    RR._ensure_orig_resolve()
    m = a.model
    depth = RR.selected_depth(m)
    j = dict(arm="R2", model=m, variant=a.variant, fold=1, depth=depth)
    micro = C.bn_batch(m, depth)
    P, P2, T, CB, AB, spec, hp, cfg, df, locked, HDF5Dataset = RR._setup(j, micro)
    native = C.variant_size(a.variant)
    from core.splits import indices_for_biopsies
    from main_utils.train_utils.dataloader_utils import create_dataloader_from_dataset
    tr = indices_for_biopsies(df, locked["inner_folds"][0]["train_biopsies"])
    y_tr = df.set_index("index").loc[tr, "y"].to_numpy()
    ds = HDF5Dataset(hdf5_file=str(C.variant_path(a.variant)), indices=df["index"].to_numpy(), transform=None,
                     processor=None, for_vision=False, cache_in_memory=False, label_names=["class"])
    dev = torch.device("cuda")
    report = {"model": m, "variant": a.variant, "depth": depth, "micro": micro}
    for mode in a.modes:
        chunk = RR.default_chunk(m, native, micro, True) if mode == "fp16" else max(1, RR.default_chunk(m, native, micro, True) // 2)
        model, res_info, ck, patch, crop = RR.build_model(j, spec, hp, cfg, T, native, chunk, 1, from_224=False)
        model = model.to(dev).train()
        tf_train, _ = C.build_transforms(cfg, native, crop)
        T.set_seed(42)
        loader = create_dataloader_from_dataset(ds, tr, cfg, "train", tf_train, None, False)
        crit = T.make_criterion(hp, y_tr, dev)
        groups = T.adamw_param_groups(model, encoder_lr=float(hp["encoder_lr"]), head_lr=float(hp["head_lr"]),
                                      weight_decay=float(hp["weight_decay"]), layerwise_decay=float(hp["layerwise_lr_decay"]),
                                      is_cnn=False)
        opt = torch.optim.AdamW(groups)
        scaler = torch.amp.GradScaler("cuda") if mode == "fp16" else None
        acc = 128 // micro
        log, it = [], iter(loader)
        for step in range(a.steps):
            opt.zero_grad(set_to_none=True)
            losses = []
            for _ in range(acc):
                xb, yb = next(it)
                yb = (yb["class"] if isinstance(yb, dict) else yb).to(dev).long()
                with torch.autocast("cuda", enabled=(mode == "fp16")):
                    out = model(xb.to(dev))
                    loss = crit(out, yb) / acc
                (scaler.scale(loss) if scaler else loss).backward()
                losses.append(float(loss) * acc)
            if scaler:
                scale_before = scaler.get_scale()
                scaler.unscale_(opt)
            enc = [p for n, p in model.named_parameters() if p.requires_grad and p.grad is not None and "head" not in n]
            gn = torch.norm(torch.stack([p.grad.float().norm() for p in enc])).item() if enc else float("nan")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if scaler:
                scaler.step(opt); scaler.update()
                skipped = scaler.get_scale() < scale_before
                log.append({"step": step, "loss": float(np.mean(losses)), "encoder_grad_norm": gn,
                            "scale": scale_before, "skipped": bool(skipped)})
            else:
                opt.step()
                log.append({"step": step, "loss": float(np.mean(losses)), "encoder_grad_norm": gn})
            print(mode, json.dumps(log[-1]), flush=True)
        report[mode] = {"chunk": chunk, "steps": log,
                        "n_skipped": sum(x.get("skipped", False) for x in log)}
        del model, opt; torch.cuda.empty_cache()
    out = C.OUT / "diagnostics" / f"amp_{m}_{a.variant}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=float))
    print(out)


if __name__ == "__main__":
    main()
