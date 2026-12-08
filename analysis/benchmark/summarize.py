"""Summary tables of the benchmark: held-out performance, calibration, paired FM-vs-ViT tests and depth curves.

Inputs
  runs/benchmark/configs/fivefold_depths.json, predictions/fivefold/, metrics/fivefold/   five-fold transformer models
  runs/benchmark/hpo_logs/depth_selection.json, metrics/depth_probe/                      depth search (3 folds)
  metrics/default_config_<cnn>_grouped/                                                   the 7 CNN baselines
  runs/ensembles/cache/<fm>_fold<k>.npz                                                   MC-dropout passes (FMs)
Outputs (results/)
  benchmark/   per_fold_metrics, encoder_overview, fold_balanced_accuracy, classwise_recall_precision,
               threshold_independent_metrics, operating_points
  calibration/ calibration, mc_dropout_uncertainty
  robustness/  paired_fm_vs_reference, matched_reference_comparison
  cohort/      cohort_composition; with the HDF5 also biopsy_composition (no biopsy identifiers) and
               overview_example_glomeruli (3 per stain and class among glomeruli that all 11 FMs classify correctly)
  finetune_depth/validation_ba_by_depth, cost/parameters_vs_performance

    python -m benchmark.summarize
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from core import encoders as E
from core.paths import HDF5_PATH, METRICS_ROOT, RESULTS_ROOT, RUNS_ROOT
from core.protocol import models_by_key
from core.stats import (BOOT_SEED, as_published, ba, bootstrap_indices, ece_score, holm, metrics_from_p, softmax_p1,
                        two_sided_p)

from . import protocol as P
from .paths import RUN_DIR
from .provenance import current_result

N_FOLDS = 5
MC_T = 20
N_TEST, N_TEST_PROLIFERATIVE, N_TEST_BIOPSIES = 1707, 504, 12
OVERVIEW_METRICS = ("acc", "ba", "f1_macro", "f1_1", "rec_1", "rec_0", "prec_1", "auroc", "auprc", "mcc", "conf",
                    "ece", "brier")
MC_METRICS = ("mean_confidence", "mean_predictive_entropy", "mean_mutual_information", "mean_predictive_variance",
              "ece")
PAIR_DEFINITION = (
    "Fold ensemble: mean of the 5 fold-model probabilities per glomerulus, threshold 0.5; difference FM minus "
    "matched ImageNet ViT; 95% CI and two-sided p from 2,000 paired resamples of the 12 held-out biopsies "
    "(both models resampled jointly; seed 20260928); Holm over the 11 pairs.")
COHORT = (  # biopsies, glomeruli, non-proliferative, proliferative
    ("Full cohort", 78, 9674, 7767, 1907),
    ("Development cohort (training + validation)", 66, 7967, 6564, 1403),
    ("Held-out test", 12, 1707, 1203, 504),
)


# ------------------------------------------------------------------ inputs
class FiveFold:
    """Held-out predictions of the five fold models of every encoder."""

    def __init__(self):
        self.depth = {k: int(v) for k, v in
                      json.loads((RUN_DIR / "configs" / "fivefold_depths.json").read_text())["depths"].items()}
        self.frames = {k: self._frames(k) for k in E.TRANSFORMER_KEYS}
        self.n_trainable = {k: self._n_trainable(k) for k in E.TRANSFORMER_KEYS}
        self.cnn_files = {k: sorted((METRICS_ROOT / E.CNN_RUN[k]).glob("*_fold[1-5].json")) for k in E.CNN_KEYS}
        for k, files in self.cnn_files.items():
            if len(files) != N_FOLDS:
                raise FileNotFoundError(f"{E.CNN_RUN[k]}: expected {N_FOLDS} fold records, found {len(files)}")

    def _frames(self, key):
        d, out = self.depth[key], []
        for f in range(1, N_FOLDS + 1):
            q = pd.read_csv(RUN_DIR / "predictions" / "fivefold" / f"{key}_d{d}_fold{f}.csv.gz")
            q = q.sort_values("patch_index").reset_index(drop=True)
            if (q["unfrozen_blocks"] != d).any() or (q["fold"] != f).any():
                raise RuntimeError(f"{key} fold {f}: depth/fold columns disagree with the file name")
            if out and not (np.array_equal(q["patch_index"], out[0]["patch_index"])
                            and np.array_equal(q["y_true"], out[0]["y_true"])):
                raise RuntimeError(f"{key} fold {f}: held-out glomeruli differ between folds")
            out.append(q)
        q = out[0]
        if len(q) != N_TEST or q["y_true"].sum() != N_TEST_PROLIFERATIVE or q["biopsy_id"].nunique() != N_TEST_BIOPSIES:
            raise RuntimeError(f"{key}: unexpected held-out set")
        return out

    def _n_trainable(self, key):
        d = self.depth[key]
        recs = [json.loads((RUN_DIR / "metrics" / "fivefold" / f"{key}_d{d}_fold{f}.json").read_text())
                for f in range(1, N_FOLDS + 1)]
        for f, r in enumerate(recs, start=1):
            if int(r["unfrozen_blocks"]) != d or int(r["fold"]) != f or r.get("test_used_for_selection"):
                raise RuntimeError(f"{key} fold {f}: metrics record does not match the five-fold run")
        n = {int(r["n_trainable"]) for r in recs}
        if len(n) != 1:
            raise RuntimeError(f"{key}: trainable parameters differ between folds")
        return n.pop()

    def replicates(self, key):
        """[(y, p)] of the 5 fold models (transformers) or the 5 training runs (CNNs)."""
        if key in E.CNN_KEYS:
            out = []
            for path in self.cnn_files[key]:
                t = json.loads(path.read_text())["all_testing_dict"]
                out.append((np.asarray(t["all_labels"]).astype(int), softmax_p1(t["all_logits"])))
            return out
        return [(q["y_true"].to_numpy(int), q["prob"].to_numpy(float)) for q in self.frames[key]]

    def source(self, key, f):
        if key in E.CNN_KEYS:
            return f"metrics/{E.CNN_RUN[key]}/{self.cnn_files[key][f - 1].name}"
        return f"runs/benchmark/predictions/fivefold/{key}_d{self.depth[key]}_fold{f}.csv.gz"

    def run_name(self, key):
        return E.CNN_RUN[key] if key in E.CNN_KEYS else f"fivefold_{key}_d{self.depth[key]}"


def per_fold_metrics(ff: FiveFold) -> pd.DataFrame:
    rows = []
    for key in E.TRANSFORMER_KEYS + E.CNN_KEYS:
        for f, (y, p) in enumerate(ff.replicates(key), start=1):
            rows.append({"model_key": key, "model": E.NAME[key], "family": E.FAMILY[key],
                         "run_name": ff.run_name(key), "fold": f, **metrics_from_p(y, p), "source": ff.source(key, f)})
    return pd.DataFrame(rows)


def encoder_overview(ff: FiveFold, folds: pd.DataFrame) -> pd.DataFrame:
    """One row per encoder: mean and s.d. over its five models of every held-out metric, sorted by mean BA."""
    spec = models_by_key()
    order = folds.groupby("model_key", sort=False)["ba"].mean().sort_values(ascending=False).index
    rows = []
    for key in order:
        m = folds[folds["model_key"] == key]
        is_cnn = key in E.CNN_KEYS
        total = int(spec[key]["n_blocks"])
        tuned = total if is_cnn else ff.depth[key]
        row = {"model_key": key, "model": E.NAME[key], "family": E.FAMILY[key], "architecture": E.ARCH[key],
               "training_recipe": "Native CNN recipe" if is_cnn else "Shared transformer recipe",
               "replicates": f"{len(m)} {'training replicates' if is_cnn else 'cross-validation fold models'}",
               "parameters_m": float(spec[key]["n_params_m"]),
               "trainable_parameters_m": float(spec[key]["n_params_m"] if is_cnn
                                               else round(ff.n_trainable[key] / 1e6, 2)),
               "finetuned_blocks": tuned, "total_blocks": total,
               "finetuning": ("full fine-tune (CNN recipe)" if is_cnn else
                              f"last {tuned} of {total} blocks" + (" (full)" if tuned == total else ""))}
        for k in OVERVIEW_METRICS:
            row[f"{k}_mean"] = float(m[k].mean())
            row[f"{k}_sd"] = float(m[k].std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def by_encoder(folds: pd.DataFrame, overview: pd.DataFrame) -> pd.DataFrame:
    """Five-fold mean and s.d. of BA and class-wise recall/precision per encoder, with its parameter counts."""
    g = folds.groupby("model_key")
    d = pd.DataFrame({
        "balanced_accuracy": g["ba"].mean(), "balanced_accuracy_sd": g["ba"].std(ddof=1),
        "nonproliferative_recall": g["rec_0"].mean(), "nonproliferative_recall_sd": g["rec_0"].std(ddof=1),
        "proliferative_recall": g["rec_1"].mean(), "proliferative_recall_sd": g["rec_1"].std(ddof=1),
        "nonproliferative_precision": g["prec_0"].mean(), "nonproliferative_precision_sd": g["prec_0"].std(ddof=1),
        "proliferative_precision": g["prec_1"].mean(), "proliferative_precision_sd": g["prec_1"].std(ddof=1),
        "n_fold_models": g.size(),
    }).reset_index()
    d.insert(1, "model", d["model_key"].map(E.SHORT))
    d.insert(2, "family", d["model_key"].map(E.FAMILY))
    t = as_published(overview).set_index("model_key")
    d["trainable_parameters_m"] = d["model_key"].map(t["trainable_parameters_m"])
    d["parameters_m"] = d["model_key"].map(t["parameters_m"])
    return d.sort_values("balanced_accuracy", ascending=False)


def fold_balanced_accuracy(folds: pd.DataFrame) -> pd.DataFrame:
    """Per-fold BA; plot_position groups the families (FMs first) and orders each by mean BA, best first."""
    mean = folds.groupby("model_key")["ba"].mean()
    order = []
    for fam in (E.CNN, E.VIT, E.FM):
        order += sorted((k for k in E.ALL_KEYS if E.FAMILY[k] == fam), key=lambda k: float(mean[k]))
    position = {k: i + 1 for i, k in enumerate(order[::-1])}
    s = folds[["model_key", "model", "family", "fold", "ba"]].copy()
    s["model"] = s["model_key"].map(E.LABEL)
    s["plot_position"] = s["model_key"].map(position)
    s["ba_mean_over_folds"] = s.groupby("model_key")["ba"].transform("mean")
    return s.sort_values(["plot_position", "fold"]).rename(columns={"ba": "balanced_accuracy"})


def threshold_independent(folds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, g in folds.groupby("model_key", sort=False):
        row = {"model": E.NAME[key], "label": E.LABEL[key], "family": E.FAMILY_SHORT[E.FAMILY[key]]}
        for m in ("auroc", "auprc", "nll"):
            row[m], row[f"{m}_sd"] = g[m].mean(), g[m].std(ddof=1)
        rows.append(row)
    return as_published(pd.DataFrame(rows)).sort_values("model")


def from_overview(overview: pd.DataFrame, cols) -> pd.DataFrame:
    t = as_published(overview)
    t["family"] = t["family"].map(E.FAMILY_SHORT)
    t["model"] = t["model_key"].map(E.LABEL)
    return t[["model", "family", *cols]]


# --------------------------------------------------------------- MC dropout
def mc_dropout(ff: FiveFold) -> pd.DataFrame:
    """T = 20 MC-dropout passes of the five-fold FM models: uncertainty and ECE, mean and s.d. over the 5 folds."""
    from benchmark.eval_mc_dropout import metrics_at_t
    cache = RUNS_ROOT / "ensembles" / "cache"
    rows = []
    for key in E.FM_KEYS:
        d = ff.depth[key]
        ref = ff.frames[key][0].set_index("patch_index")["y_true"]
        for f in range(1, N_FOLDS + 1):
            with np.load(cache / f"{key}_fold{f}.npz") as z:
                if int(z["depth"]) != d or int(z["fold"]) != f or int(z["mc_T"]) != MC_T or str(z["fm"]) != key:
                    raise RuntimeError(f"{key} fold {f}: MC cache does not match the five-fold model")
                y = z["test_y"].astype(int)
                if not np.array_equal(y, ref.loc[z["test_idx"]].to_numpy()):
                    raise RuntimeError(f"{key} fold {f}: MC cache labels differ from the five-fold predictions")
                p1 = np.asarray(z["test_mc_p1"], dtype=np.float64)
            with np.errstate(divide="ignore"):
                L = np.stack([np.log(1.0 - p1), np.log(p1)], axis=-1)   # log-probabilities as logits
            m = metrics_at_t(y, L, MC_T)
            rows.append(dict(model_key=key, fold=f, ba=m["ba"], ece=float(ece_score(y, np.exp(L[..., 1]).mean(0))[0]),
                             **{c: m[c] for c in MC_METRICS[:-1]}))
    raw = pd.DataFrame(rows)
    mc_ba = as_published(pd.DataFrame({"model_key": E.FM_KEYS, "ba": [raw.loc[raw["model_key"] == k, "ba"].mean()
                                                                      for k in E.FM_KEYS]}))
    mc_ba = mc_ba.set_index("model_key")["ba"]
    pf = as_published(raw)
    agg = pf.groupby("model_key")[list(MC_METRICS)].agg(["mean", "std"])
    agg.columns = [f"{c}_{'mean' if s == 'mean' else 'sd'}" for c, s in agg.columns]
    agg = agg.reset_index()
    agg.insert(1, "model", agg["model_key"].map(E.NAME))
    agg["mc_balanced_accuracy"] = agg["model_key"].map(mc_ba)
    agg["n_fold_models"] = agg["model_key"].map(pf.groupby("model_key").size())
    return agg.sort_values("mc_balanced_accuracy", ascending=False)


# ---------------------------------------------------------- paired FM vs ViT
def glomerulus_table(ff: FiveFold) -> pd.DataFrame:
    """Fold-ensemble probability (mean of the 5 models) per encoder and held-out glomerulus."""
    cols = ["model_key", "patch_index", "biopsy_id", "y_true", "prob"]
    preds = pd.concat([q.assign(model_key=k)[cols] for k in E.TRANSFORMER_KEYS for q in ff.frames[k]],
                      ignore_index=True)
    g = preds.groupby(["model_key", "patch_index"], as_index=False).agg(
        biopsy_id=("biopsy_id", "first"), y_true=("y_true", "first"), prob=("prob", "mean"))
    g = g.rename(columns={"patch_index": "glomerulus"})
    # the CNN test loader visits the held-out glomeruli in file order, i.e. by patch_index
    ref = ff.frames[E.TRANSFORMER_KEYS[0]][0]
    cnn = []
    for key in E.CNN_KEYS:
        reps = ff.replicates(key)
        y = reps[0][0]
        if not all(np.array_equal(r[0], y) for r in reps) or not np.array_equal(y, ref["y_true"].to_numpy()):
            raise RuntimeError(f"{key}: CNN test labels are not in held-out file order")
        cnn.append(pd.DataFrame({"model_key": key, "glomerulus": np.arange(len(y)),
                                 "biopsy_id": ref["biopsy_id"].to_numpy(), "y_true": y,
                                 "prob": np.vstack([r[1] for r in reps]).mean(0)}))
    return pd.concat([g, *cnn], ignore_index=True)


def paired_tests(glom: pd.DataFrame):
    """Per-encoder biopsy-bootstrap CI of the fold-ensemble BA, then the paired FM-minus-ViT differences in BA and
    AUROC on shared resamples. One generator (seed 20260928) is used in this order: every encoder, then every pair."""
    rng = np.random.default_rng(BOOT_SEED)
    single, frames = {}, {}
    for key, g in glom.groupby("model_key", sort=False):
        g = g.sort_values("glomerulus")
        y, p, b = g["y_true"].to_numpy(int), g["prob"].to_numpy(float), g["biopsy_id"].to_numpy()
        vals = np.array([ba(y[i], p[i]) for i in bootstrap_indices(b, rng)])
        single[key] = (np.percentile(vals, 2.5), np.percentile(vals, 97.5))
        frames[key] = g.set_index("glomerulus")
    rows = []
    for fm, ref, label in E.PAIRS:
        a, b = frames[fm], frames[ref]
        common = a.index.intersection(b.index)
        a, b = a.loc[common], b.loc[common]
        assert (a["y_true"].to_numpy() == b["y_true"].to_numpy()).all(), (fm, ref)
        y = a["y_true"].to_numpy(int)
        pa, pb = a["prob"].to_numpy(float), b["prob"].to_numpy(float)
        idx = bootstrap_indices(a["biopsy_id"].to_numpy(), rng)
        d_ba = np.array([ba(y[i], pa[i]) - ba(y[i], pb[i]) for i in idx])
        d_auc = np.array([roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]) for i in idx])
        rows.append(dict(fm=fm, ref=ref, match=label, ba_fm=ba(y, pa), ba_ref=ba(y, pb),
                         delta_balanced_accuracy=ba(y, pa) - ba(y, pb),
                         delta_ci95_lo=float(np.percentile(d_ba, 2.5)), delta_ci95_hi=float(np.percentile(d_ba, 97.5)),
                         bootstrap_p=two_sided_p(d_ba),
                         delta_auroc=roc_auc_score(y, pa) - roc_auc_score(y, pb),
                         delta_auroc_ci95_lo=float(np.percentile(d_auc, 2.5)),
                         delta_auroc_ci95_hi=float(np.percentile(d_auc, 97.5)),
                         auroc_bootstrap_p=two_sided_p(d_auc)))
    t = pd.DataFrame(rows)
    t["holm_adjusted_p"] = holm(t["bootstrap_p"])
    t["auroc_holm_adjusted_p"] = holm(t["auroc_bootstrap_p"])
    return single, t


def paired_table(t: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"pathology_model": t["fm"].map(E.NAME), "reference": t["ref"].map(E.NAME),
                        "reference_class": t["match"], "status": "complete"})
    cols = ["delta_balanced_accuracy", "delta_ci95_lo", "delta_ci95_hi", "bootstrap_p", "holm_adjusted_p",
            "delta_auroc", "delta_auroc_ci95_lo", "delta_auroc_ci95_hi", "auroc_bootstrap_p", "auroc_holm_adjusted_p"]
    out[cols] = t[cols]
    out["definition"] = PAIR_DEFINITION
    return out


def matched_comparison(single: dict, t: pd.DataFrame) -> pd.DataFrame:
    g = pd.DataFrame({
        "pair": t["fm"].map(E.SHORT) + " vs " + t["ref"].map(E.SHORT),
        "foundation_model": t["fm"].map(E.SHORT), "imagenet_vit": t["ref"].map(E.SHORT), "match": t["match"],
        "ba_fm": t["ba_fm"], "ba_fm_ci95_lo": [single[k][0] for k in t["fm"]],
        "ba_fm_ci95_hi": [single[k][1] for k in t["fm"]],
        "ba_vit": t["ba_ref"], "ba_vit_ci95_lo": [single[k][0] for k in t["ref"]],
        "ba_vit_ci95_hi": [single[k][1] for k in t["ref"]],
        "delta_ba": t["ba_fm"] - t["ba_ref"], "delta_ci95_lo": t["delta_ci95_lo"],
        "delta_ci95_hi": t["delta_ci95_hi"], "bootstrap_p": t["bootstrap_p"], "holm_adjusted_p": t["holm_adjusted_p"],
    })
    g = as_published(g)
    g["holm_significant"] = g["holm_adjusted_p"] < 0.05
    return g.sort_values("ba_fm").reset_index(drop=True)


# ------------------------------------------------------------- depth curves
def validation_ba_by_depth() -> pd.DataFrame:
    """Mean and s.d. of validation BA over the 3 development folds at each fine-tuned depth, selected depth marked."""
    probe = lambda k, d: RUN_DIR / "metrics" / "depth_probe" / f"{k}_d{d}_inner.json"
    chosen = json.loads((RUN_DIR / "hpo_logs" / "depth_selection.json").read_text()).get("selected", {})
    rows = []
    for key in E.DEPTH_KEYS:
        sel = chosen.get(key)
        if sel is None and (RUN_DIR / "hpo_logs" / key / "selected.json").exists():
            sel = json.loads((RUN_DIR / "hpo_logs" / key / "selected.json").read_text())
        selected = int(sel["selected_depth"]) if sel else -1
        if key in P.MIN_PROBE_SCHEMA_BY_MODEL and selected >= 0:   # selection only counts with a current probe
            path = probe(key, selected)
            if not path.exists() or not current_result(key, json.loads(path.read_text())):
                selected = -1
        for depth in P.requested_depths_for(key):
            if not probe(key, depth).exists():
                continue
            rec = json.loads(probe(key, depth).read_text())
            if not current_result(key, rec) or rec.get("skipped") or "mean_metrics" not in rec:
                continue
            d = int(rec["trainable_depth"])
            rows.append({"model": E.LABEL[key], "unfrozen_blocks": d, "ba_mean": rec["mean_metrics"]["ba"],
                         "ba_sd": rec.get("ba_std", float("nan")), "selected": d == selected})
    df = pd.DataFrame(rows)
    df["order"] = df["model"].map({E.LABEL[k]: i for i, k in enumerate(E.DEPTH_KEYS)})
    return df.sort_values(["order", "unfrozen_blocks"]).drop(columns="order")


# ------------------------------------------------------------------ cohort
def cohort_tables(ff: FiveFold):
    """Per-biopsy composition (set, centre, glomeruli, proliferative, glomeruli per stain), and the overview
    example glomeruli: 3 per stain and class, drawn (seed 4) among held-out glomeruli that the fold ensembles of
    all 11 FMs classify correctly."""
    import h5py
    stain_name = {"he": "H&E", "pas": "PAS", "tri": "Trichrome", "jones": "Jones silver"}
    with h5py.File(HDF5_PATH, "r") as f:
        vocab = [v.decode() if isinstance(v, bytes) else str(v) for v in f["meta_vocab/stain_compressed"][:]]
        d = pd.DataFrame({"b": f["meta/biopsy_id"][:], "c": f["meta/center"][:], "y": f["labels/class"][:]})
        d["s"] = [stain_name[vocab[int(x)]] for x in f["meta/stain_compressed"][:]]
    centre = {0: "Cologne", 1: "Stanford", 2: "Chicago"}
    ref = ff.frames[E.TRANSFORMER_KEYS[0]][0]
    test_b = set(ref["biopsy_id"])
    rows = []
    for b, g in d.groupby("b"):
        rows.append(dict(set="Held-out test" if b in test_b else "Development", centre=centre[int(g.c.iloc[0])],
                         glomeruli=len(g), proliferative=int(g.y.sum()),
                         **{f"{k}_glomeruli": int((g.s == v).sum()) for k, v in
                            (("he", "H&E"), ("pas", "PAS"), ("trichrome", "Trichrome"), ("jones", "Jones silver"))}))
    t = pd.DataFrame(rows)
    t["order"] = t.centre.map({"Cologne": 0, "Stanford": 1, "Chicago": 2})
    t = t.sort_values(["set", "order", "glomeruli", "proliferative"], ascending=[True, True, False, False])

    y = ref["y_true"].to_numpy()
    correct = np.all([(np.vstack([p for _, p in ff.replicates(k)]).mean(0) >= 0.5) == y for k in E.FM_KEYS], axis=0)
    pool = ref.assign(stain=d["s"].to_numpy()[ref["patch_index"].to_numpy()])[correct]
    rng = np.random.default_rng(4)
    ex = []
    for st in ("H&E", "PAS", "Trichrome", "Jones silver"):
        for c in (0, 1):
            pick = rng.choice(pool[(pool.stain == st) & (pool.y_true == c)].patch_index, 3, replace=False)
            ex += [dict(stain=st, y_true=c, draw=k, hdf5_index=int(i)) for k, i in enumerate(pick)]
    return t.drop(columns="order"), pd.DataFrame(ex)


def write(df: pd.DataFrame, rel: str) -> None:
    path = RESULTS_ROOT / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"{rel}: {len(df)} rows")


def main() -> None:
    ff = FiveFold()
    folds = per_fold_metrics(ff)
    overview = encoder_overview(ff, folds)
    d = by_encoder(folds, overview)
    write(folds.sort_values(["model_key", "fold"]), "benchmark/per_fold_metrics.csv")
    write(overview, "benchmark/encoder_overview.csv")
    write(fold_balanced_accuracy(folds), "benchmark/fold_balanced_accuracy.csv")
    write(d[["model", "family", "n_fold_models", "balanced_accuracy", "nonproliferative_recall",
             "nonproliferative_recall_sd", "proliferative_recall", "proliferative_recall_sd",
             "nonproliferative_precision", "nonproliferative_precision_sd", "proliferative_precision",
             "proliferative_precision_sd"]], "benchmark/classwise_recall_precision.csv")
    write(threshold_independent(folds), "benchmark/threshold_independent_metrics.csv")
    write(from_overview(overview, ["rec_0_mean", "rec_1_mean", "ece_mean", "parameters_m"]),
          "benchmark/operating_points.csv")
    write(from_overview(overview, ["ba_mean", "ece_mean", "conf_mean", "parameters_m"]), "calibration/calibration.csv")
    write(d[["model", "family", "trainable_parameters_m", "parameters_m", "n_fold_models", "balanced_accuracy",
             "balanced_accuracy_sd"]], "cost/parameters_vs_performance.csv")
    write(mc_dropout(ff), "calibration/mc_dropout_uncertainty.csv")
    single, pairs = paired_tests(glomerulus_table(ff))
    write(paired_table(pairs), "robustness/paired_fm_vs_reference.csv")
    write(matched_comparison(single, pairs), "robustness/matched_reference_comparison.csv")
    write(pd.DataFrame(COHORT, columns=["set", "biopsies", "glomeruli", "non_proliferative", "proliferative"]),
          "cohort/cohort_composition.csv")
    write(validation_ba_by_depth(), "finetune_depth/validation_ba_by_depth.csv")
    if HDF5_PATH.exists():
        biopsies, examples = cohort_tables(ff)
        write(biopsies, "cohort/biopsy_composition.csv")
        write(examples, "cohort/overview_example_glomeruli.csv")
    else:
        print(f"{HDF5_PATH} not found: cohort/biopsy_composition.csv and overview_example_glomeruli.csv skipped")


if __name__ == "__main__":
    main()
