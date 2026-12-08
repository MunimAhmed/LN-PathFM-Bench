"""Summary tables of the input-resolution study (224, 384 and 512 px of the same field of view, best fold).

Inputs: the resolution runs (runs/resolution/) and the 224 px depth-search predictions (runs/benchmark/), through
resolution.analyze. Every interval is a biopsy-cluster bootstrap over the 12 held-out biopsies (10,000 multinomial
resamples, seed 20261013); the same resamples are used for every model.
Outputs (results/resolution/):
  input_size_contrasts               each larger input minus 224 px (fine-tuned and frozen arms; Holm per arm and size;
                                     EfficientNet-B5 with its native recipe)
  balanced_accuracy_by_input_size    held-out BA and 95% CI per arm, model and input size
  references_at_best_size            the FMs at 224 px and the ViT-g/14 and EfficientNet-B5 references at their best
                                     validated size, each against Virchow2 at 224 px
  virchow2_depth_at_512              Virchow2 at 512 px with 10-26 fine-tuned blocks

    python -m resolution.summarize
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from benchmark.summarize import write
from resolution import analyze as A
from resolution import common as C

SIZES = ("r224",) + C.STAGE1_SIZES
FM4 = ("virchow2", "uni2", "conch", "glopath")


def boot_weights():
    """(N_BOOT x 12) multinomial biopsy weights and the sorted held-out biopsy ids they refer to."""
    rng = np.random.default_rng(A.SEED)
    split = json.loads((C.PROBE / "configs/fold_splits.json").read_text())["locked"]
    bios = np.array(sorted({str(b) for b in split["test_biopsies"]}))
    return rng.multinomial(len(bios), np.full(len(bios), 1 / len(bios)), size=A.N_BOOT).astype(float), bios


def ba_ci(preds, w, bios):
    cnt = A._per_biopsy_counts(next(iter(preds.values())), bios)
    bt = A._ba(w @ cnt)
    bt = bt[np.isfinite(bt)]
    return float(A._ba(cnt.sum(0))), np.percentile(bt, 2.5), np.percentile(bt, 97.5)


def contrasts():
    """resolution.analyze comparisons; the fine-tuned EfficientNet-B5 uses its native recipe (RN) where it ran.
    Returns the table and whether the native-recipe runs exist."""
    df = A.compute()
    rn = df[df["table"] == "RN_vs_224"]
    if rn.empty:
        return df, False
    df = df[~((df["table"] == "R2_vs_224") & (df["model"] == "efficientnet_b5"))].copy()
    rn = rn.copy()
    rn["table"] = "R2_vs_224"
    rn["a"] = rn["a"].str.replace("RN", "R2")
    rn["family"] = rn["family"].str.replace("RN_", "R2_")
    df = pd.concat([df, rn], ignore_index=True)
    for size in C.STAGE1_SIZES:   # Holm again over the fine-tuned models of each size
        g = df[(df["table"] == "R2_vs_224") & (df["a"].str.endswith(size))]
        if len(g):
            df.loc[g.index, "ba_p_holm_present"] = A.holm(g["ba_p"].to_numpy())
            full = len(g) == len(C.PLAN_PANEL)
            df.loc[g.index, "family_complete"] = full
            df.loc[g.index, "ba_p_holm"] = df.loc[g.index, "ba_p_holm_present"] if full else np.nan
    return df, True


def by_input_size(native_cnn: bool) -> pd.DataFrame:
    w, bios = boot_weights()
    rows = []
    for arm, models in (("R2", C.PLAN_PANEL), ("R1", C.PLAN_FROZEN)):
        for m in models:
            depth = A.selected_depth(m) if arm == "R2" else 0
            for v in SIZES:
                if arm == "R2" and m == "efficientnet_b5" and native_cnn:
                    preds, _ = A.run_preds("RN", m, v)
                else:
                    preds, _ = A.ref_224(m, depth) if v == "r224" else A.run_preds(arm, m, v)
                if not preds:
                    rows.append({"arm": arm, "model": m, "variant": v, "status": "pending"})
                    continue
                ba, lo, hi = ba_ci(preds, w, bios)
                rows.append({"arm": arm, "model": m, "variant": v, "status": "done", "ba": ba, "lo": float(lo),
                             "hi": float(hi)})
    return pd.DataFrame(rows)


def references_at_best_size() -> pd.DataFrame:
    w, bios = boot_weights()

    def best_size(arm, m):
        val = {}
        for v in C.STAGE1_SIZES:
            _, va = A.run_preds(arm, m, v)
            if va:
                val[v] = next(iter(va.values()))
        return max(val, key=val.get) if val else None

    bars = [(m, "R2", "r224") for m in FM4]
    bars += [("vit_giant_baseline", "R2", best_size("R2", "vit_giant_baseline")),
             ("efficientnet_b5", "RN", best_size("RN", "efficientnet_b5"))]
    ref = A.ref_224("virchow2", A.selected_depth("virchow2"))[0]
    rows, pv = [], []
    for m, arm, v in bars:
        pr = A.ref_224(m, A.selected_depth(m))[0] if (arm == "R2" and v == "r224") else A.run_preds(arm, m, v)[0]
        ba, lo, hi = ba_ci(pr, w, bios)
        row = dict(model=m, input_size=int(v[1:]), ba_pct=100 * ba, ci95_lo_pct=100 * lo, ci95_hi_pct=100 * hi,
                   diff_vs_virchow2_pp=np.nan, holm_p=np.nan)
        if m in ("vit_giant_baseline", "efficientnet_b5"):
            res = A.paired({1: next(iter(pr.values()))}, {1: next(iter(ref.values()))}, w, bios)
            pv.append(res["ba_p"])
            row["diff_vs_virchow2_pp"] = 100 * res["ba_diff"]
        rows.append(row)
    t = pd.DataFrame(rows)
    t.loc[t.diff_vs_virchow2_pp.notna(), "holm_p"] = A.holm(np.array(pv))
    return t


def virchow2_depth_at_512() -> pd.DataFrame:
    w, bios = boot_weights()
    sel = A.selected_depth("virchow2")
    rows = []
    for depth in (10, 14, 18, 22, 26):
        preds = A.run_preds("R2", "virchow2", "r512")[0] if depth == sel else A.run_preds("C3", "virchow2", "r512", depth)[0]
        if not preds:
            continue
        ba, lo, hi = ba_ci(preds, w, bios)
        rows.append(dict(input_size=512, unfrozen_blocks=depth, selected_depth=depth == sel, ba_pct=100 * ba,
                         ci95_lo_pct=100 * lo, ci95_hi_pct=100 * hi))
    ba, _, _ = ba_ci(A.ref_224("virchow2", sel)[0], w, bios)
    rows.append(dict(input_size=224, unfrozen_blocks=sel, selected_depth=True, ba_pct=100 * ba,
                     ci95_lo_pct=np.nan, ci95_hi_pct=np.nan))
    return pd.DataFrame(rows)


def main() -> None:
    df, native_cnn = contrasts()
    write(df, "resolution/input_size_contrasts.csv")
    write(by_input_size(native_cnn), "resolution/balanced_accuracy_by_input_size.csv")
    write(references_at_best_size(), "resolution/references_at_best_size.csv")
    write(virchow2_depth_at_512(), "resolution/virchow2_depth_at_512.csv")


if __name__ == "__main__":
    main()
