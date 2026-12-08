"""Ensembles of the five-fold models on the held-out biopsies.

Inputs: the five-fold held-out predictions and validation records (runs/benchmark/), the CNN baselines (metrics/),
and the out-of-fold development probabilities of the five-fold FM models (runs/ensembles/meta/oof.npz, written by
ensembles.build_pool) with their cache (runs/ensembles/cache/).
Outputs (results/ensembles/):
  voting_ensembles.csv   top-3..6 FMs ranked by validation BA, 8 combination rules, vs the best single FM
  family_ensembles.csv   per family: best single model and best top-n soft vote (both chosen on the test set)
  ensemble_methods.csv   voting, stacking and boosting on the same members; meta-learners fit on out-of-fold scores

Every member is the fold ensemble of an encoder (mean of its 5 fold-model probabilities). Differences use the paired
biopsy bootstrap (2,000 resamples, seed 20261001).

    python -m ensembles.summarize
"""
from __future__ import annotations

import json

import h5py
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from benchmark.paths import RUN_DIR
from benchmark.summarize import FiveFold, write
from core import encoders as E
from core.paths import HDF5_PATH, study_dirs
from core.stats import THR, ba, bootstrap_indices

SEED = 20261001
TOP_K = (3, 4, 5, 6)
REFERENCE = "virchow2"   # reference of the method comparison: the Virchow2 fold ensemble
RULES = {"soft vote": "Mean probability", "weighted soft vote": "Weighted mean probability",
         "median vote": "Median probability", "trimmed mean": "Trimmed mean probability",
         "logit average": "Mean log-odds", "majority vote": "Majority vote",
         "weighted majority vote": "Weighted majority vote", "most-confident member": "Most confident FM"}
LEARNED = (("Logistic regression", "Stacking"), ("L1 logistic regression", "Stacking"),
           ("Balanced logistic regression", "Stacking"), ("Random forest", "Stacking"),
           ("Gradient boosting", "Boosting"), ("AdaBoost", "Boosting"))
CACHE = study_dirs("ensembles")[0] / "cache"


def combine(probs, rule, weights=None):
    P = np.vstack(probs)
    if rule == "soft vote":
        return P.mean(0)
    if rule == "weighted soft vote":
        w = np.asarray(weights, float)
        w = w / w.sum()
        return (w[:, None] * P).sum(0)
    if rule == "logit average":
        L = np.log(np.clip(P, 1e-7, 1 - 1e-7) / np.clip(1 - P, 1e-7, 1))
        return 1 / (1 + np.exp(-L.mean(0)))
    if rule == "median vote":
        return np.median(P, 0)
    if rule == "trimmed mean":   # drop the highest and lowest member, then average
        Q = np.sort(P, 0)
        return Q[1:-1].mean(0) if len(P) >= 3 else P.mean(0)
    if rule in ("majority vote", "weighted majority vote"):
        w = np.ones(len(P)) if rule == "majority vote" else np.asarray(weights, float)
        votes = (w[:, None] * (P >= THR)).sum(0) / w.sum()
        return np.where(votes > .5, 1.0, np.where(votes < .5, 0.0, P.mean(0)))   # ties fall back to the soft vote
    if rule == "most-confident member":   # per glomerulus, the member farthest from 0.5
        j = np.abs(P - .5).argmax(0)
        return P[j, np.arange(P.shape[1])]
    raise ValueError(rule)


def recalls(y, p):
    pred = (np.asarray(p) >= THR).astype(int)
    return float((pred[y == 0] == 0).mean()), float((pred[y == 1] == 1).mean())


def validation_ba(ff: FiveFold, keys) -> dict:
    """Mean validation BA of the 5 fold models (ranks the ensemble members; never the test set)."""
    out = {}
    for k in keys:
        v = [json.loads((RUN_DIR / "metrics" / "fivefold" / f"{k}_d{ff.depth[k]}_fold{f}.json").read_text())
             ["validation"]["ba"] for f in range(1, 6)]
        out[k] = float(np.mean(v))
    return out


def voting_and_family(y, bios, reps, val_ba):
    prob = {k: v.mean(0) for k, v in reps.items()}
    fm_rank = sorted(E.FM_KEYS, key=lambda k: -val_ba[k])
    ref = max(E.FM_KEYS, key=lambda k: ba(y, prob[k]))   # best single FM on the test set
    idx = bootstrap_indices(bios, np.random.default_rng(SEED))
    ref_b = np.array([ba(y[i], prob[ref][i]) for i in idx])
    r0, r1 = recalls(y, prob[ref])
    rows = [dict(ensemble=f"Best single FM ({E.NAME[ref]})", k=1, rule="single", members=E.NAME[ref],
                 ba=ba(y, prob[ref]), recall_nonproliferative=r0, recall_proliferative=r1,
                 delta_vs_reference=0.0, ci95_lo=0.0, ci95_hi=0.0, p_boot_le0=np.nan)]
    for k in TOP_K:
        ks = fm_rank[:k]
        for rule in RULES:
            p = combine([prob[m] for m in ks], rule, weights=[val_ba[m] - 0.5 for m in ks])
            d = np.array([ba(y[i], p[i]) for i in idx]) - ref_b
            r0, r1 = recalls(y, p)
            rows.append(dict(ensemble=f"Top-{k} FMs", k=k, rule=rule, members=", ".join(E.NAME[m] for m in ks),
                             ba=ba(y, p), recall_nonproliferative=r0, recall_proliferative=r1,
                             delta_vs_reference=ba(y, p) - ba(y, prob[ref]),
                             ci95_lo=float(np.percentile(d, 2.5)), ci95_hi=float(np.percentile(d, 97.5)),
                             p_boot_le0=float((d <= 0).mean())))
    fam = []
    for name, keys in (("Pathology FMs", E.FM_KEYS), ("Natural-image ViTs", E.VIT_KEYS), ("ImageNet CNNs", E.CNN_KEYS)):
        order = sorted(keys, key=lambda k: -ba(y, prob[k]))
        best = order[0]
        cand = {n: combine([prob[m] for m in order[:n]], "soft vote") for n in range(2, min(6, len(order)) + 1)}
        n_best = max(cand, key=lambda n: ba(y, cand[n]))
        for kind, label, pp in (("best single", f"Best single: {E.NAME[best]}", prob[best]),
                                ("best ensemble", f"Best ensemble: top-{n_best}", cand[n_best])):
            bb = np.array([ba(y[i], pp[i]) for i in idx])
            r0, r1 = recalls(y, pp)
            single = kind == "best single"
            fam.append(dict(family=name, entry=label, kind=kind, n_members=1 if single else n_best,
                            members=E.NAME[best] if single else ", ".join(E.NAME[m] for m in order[:n_best]),
                            ba=ba(y, pp), recall_nonproliferative=r0, recall_proliferative=r1,
                            ci95_lo=float(np.percentile(bb, 2.5)), ci95_hi=float(np.percentile(bb, 97.5))))
    return pd.DataFrame(rows), pd.DataFrame(fam)


def out_of_fold(keys):
    """Out-of-fold P(proliferative) on the development glomeruli, and the depth of the checkpoints that scored them."""
    with np.load(CACHE.parent / "meta" / "oof.npz") as z:
        idx, y = z["index"].astype(np.int64), z["y"].astype(int)
        fms = [str(s) for s in z["fms"]]
        logits = z["logits"][0].astype(np.float64)   # view 0 = identity, (N, K, 2)
    e = np.exp(logits - logits.max(-1, keepdims=True))
    prob = {k: e[:, fms.index(k), 1] / e[:, fms.index(k), :].sum(-1) for k in keys}
    depths = {}
    for k in keys:
        ds = set()
        for f in range(1, 6):
            with np.load(CACHE / f"{k}_fold{f}.npz") as c:
                ds.add(int(c["depth"]))
        if len(ds) != 1:
            raise RuntimeError(f"{k}: out-of-fold cache mixes depths {sorted(ds)}")
        depths[k] = ds.pop()
    if HDF5_PATH.exists():
        with h5py.File(HDF5_PATH, "r") as f:
            if not np.array_equal(f["labels/class"][:][idx].astype(int), y):
                raise RuntimeError("out-of-fold labels do not match the image file")
    return y, prob, depths


def fit_meta(name, X, y):
    clf = {
        "Logistic regression": lambda: LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000),
        "L1 logistic regression": lambda: LogisticRegression(C=1.0, penalty="l1", solver="saga", max_iter=5000,
                                                             random_state=SEED),
        "Balanced logistic regression": lambda: LogisticRegression(C=1.0, solver="lbfgs", class_weight="balanced",
                                                                   max_iter=2000),
        "Random forest": lambda: RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=20,
                                                        random_state=SEED, n_jobs=4),
        "Gradient boosting": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.08, max_iter=200,
                                                                    min_samples_leaf=30, l2_regularization=1.0,
                                                                    random_state=SEED),
        "AdaBoost": lambda: AdaBoostClassifier(n_estimators=150, learning_rate=0.6, random_state=SEED),
    }[name]()
    clf.fit(X, y)
    return clf, list(clf.classes_).index(1)


def method_comparison(ff: FiveFold, y, bios, val_ba):
    """Single models, voting rules and meta-learners on the top 3-6 FMs, each against the Virchow2 fold ensemble."""
    fm_rank = sorted(E.FM_KEYS, key=lambda k: -val_ba[k])
    loaded = list(dict.fromkeys(fm_rank[:max(TOP_K)] + [REFERENCE]))
    y_oof, oof, depths = out_of_fold(loaded)
    chosen = json.loads((RUN_DIR / "hpo_logs" / "depth_selection.json").read_text())["selected"]
    selected = {k: int(chosen[k]["selected_depth"]) for k in loaded}
    test_p = {}
    for k in loaded:
        if depths[k] != ff.depth[k]:
            raise RuntimeError(f"{k}: out-of-fold depth {depths[k]} differs from the five-fold depth {ff.depth[k]}")
        test_p[k] = np.vstack([p for _, p in ff.replicates(k)]).mean(0)
    idx = bootstrap_indices(bios, np.random.default_rng(SEED))
    ref_p = test_p[REFERENCE]
    rows = []

    def add(family, method, k, ks, p_test, p_dev):
        spec, sens = recalls(y, p_test)
        d = np.array([ba(y[i], p_test[i]) - ba(y[i], ref_p[i]) for i in idx])
        rows.append(dict(method_family=family, method=method, k=k, members=", ".join(E.NAME[m] for m in ks),
                         dev_ba=ba(y_oof, p_dev), ba=ba(y, p_test), specificity=spec, sensitivity=sens,
                         delta_vs_top_cv_fm=ba(y, p_test) - ba(y, ref_p),
                         ci95_lo=float(np.percentile(d, 2.5)), ci95_hi=float(np.percentile(d, 97.5)),
                         p_boot_le0=float((d <= 0).mean()),
                         probability_depth=", ".join(f"{E.NAME[m]}:{depths[m]}" for m in ks),
                         selected_depth=", ".join(f"{E.NAME[m]}:{selected[m]}" for m in ks),
                         reference=f"{E.NAME[REFERENCE]} (five-fold fold ensemble)", reference_test_ba=ba(y, ref_p)))

    for key in dict.fromkeys((REFERENCE, fm_rank[0], fm_rank[1])):
        add("Single model", E.NAME[key], 1, [key], test_p[key], oof[key])
    for k in TOP_K:
        ks = fm_rank[:k]
        w = [val_ba[m] - 0.5 for m in ks]
        X_dev, X_test = np.column_stack([oof[m] for m in ks]), np.column_stack([test_p[m] for m in ks])
        for rule, label in RULES.items():
            add("Voting", label, k, ks, combine([test_p[m] for m in ks], rule, weights=w),
                combine([oof[m] for m in ks], rule, weights=w))
        for name, family in LEARNED:
            clf, col = fit_meta(name, X_dev, y_oof)
            add(family, name, k, ks, clf.predict_proba(X_test)[:, col], clf.predict_proba(X_dev)[:, col])
    out = pd.DataFrame(rows)
    # figure labels: the single models and the best-on-development entry of each method family
    out["annotate"] = out["method_family"] == "Single model"
    for family in ("Voting", "Stacking", "Boosting"):
        sub = out[out.method_family == family]
        best = sub[np.isclose(sub["dev_ba"], sub["dev_ba"].max())].sort_values(["k", "method"])
        out.loc[best.index[0], "annotate"] = True
    short = {"Weighted majority vote": "Weighted majority", "Balanced logistic regression": "Balanced logistic",
             "L1 logistic regression": "L1 logistic"}
    out["label"] = [("" if not r.annotate else short.get(r.method, r.method) if r.method_family == "Single model"
                     else f"{short.get(r.method, r.method)}\n{int(r.k)} FMs") for r in out.itertuples()]
    return out


def main() -> None:
    ff = FiveFold()
    ref = ff.frames[E.TRANSFORMER_KEYS[0]][0]
    y, bios = ref["y_true"].to_numpy(int), ref["biopsy_id"].to_numpy()
    reps = {}
    for k in E.ALL_KEYS:
        r = ff.replicates(k)
        if not all(np.array_equal(yy, y) for yy, _ in r):
            raise RuntimeError(f"{k}: held-out labels are not in patch order")
        reps[k] = np.vstack([p for _, p in r])
    val_ba = validation_ba(ff, E.TRANSFORMER_KEYS)
    voting, family = voting_and_family(y, bios, reps, val_ba)
    write(voting, "ensembles/voting_ensembles.csv")
    write(family, "ensembles/family_ensembles.csv")
    write(method_comparison(ff, y, bios, val_ba), "ensembles/ensemble_methods.csv")


if __name__ == "__main__":
    main()
