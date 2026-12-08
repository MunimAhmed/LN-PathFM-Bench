"""Command line of the benchmark: split lock, depth search, depth selection, held-out evaluation.

    python -m benchmark lock
    python -m benchmark job --index 0          # one (model, depth) probe on the 3 development folds
    python -m benchmark select
    python -m benchmark status
    python -m benchmark eval-test --index 0
    python -m benchmark mc --index 0
"""

from __future__ import annotations

import argparse
import logging
import sys

from .paths import PROJECT_ROOT, SRC_ROOT, ensure_dirs

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT / "analysis") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "analysis"))


def _setup_log(name: str) -> None:
    from .paths import RUN_DIR

    ensure_dirs()
    log_path = RUN_DIR / "execution_logs" / f"{name}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.FileHandler(log_path), logging.StreamHandler(sys.stdout)],
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Lupus nephritis benchmark: depth search and held-out evaluation")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("lock", help="Lock the 12-biopsy hold-out and the 3 development folds")
    p_job = sub.add_parser("job", help="SLURM helper: last-N inner probe for PROBE_JOBS[i]")
    p_job.add_argument("--index", type=int, required=True)
    p_job.add_argument("--force", action="store_true", help="Retrain even if probe JSON exists")
    p_depth = sub.add_parser("depth", help="Run last-N inner probe for one model/depth")
    p_depth.add_argument("--model", required=True)
    p_depth.add_argument("--depth", type=int, required=True)
    p_depth.add_argument("--force", action="store_true", help="Retrain even if probe JSON exists")
    sub.add_parser("select", help="Pick last-N from completed inner probes")
    sub.add_parser("status", help="Print probe completion")
    p_eval = sub.add_parser(
        "eval-test",
        help="Score an existing inner-fold checkpoint on the locked test (no selection)",
    )
    p_eval.add_argument("--index", type=int, required=True)
    p_eval.add_argument("--force", action="store_true", help="Re-score even if test JSON exists")
    p_eval_one = sub.add_parser("eval-test-one", help="Score one (model, depth) on locked test")
    p_eval_one.add_argument("--model", required=True)
    p_eval_one.add_argument("--depth", type=int, required=True)
    p_eval_one.add_argument("--force", action="store_true", help="Re-score even if test JSON exists")
    p_mc = sub.add_parser(
        "mc",
        help="Monte Carlo dropout (T=20) on a selected-depth inner checkpoint",
    )
    p_mc.add_argument("--index", type=int, required=True)
    p_mc.add_argument("--force", action="store_true")
    p_mc_one = sub.add_parser("mc-one", help="MC dropout for one (model, depth)")
    p_mc_one.add_argument("--model", required=True)
    p_mc_one.add_argument("--depth", type=int, required=True)
    p_mc_one.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    if args.cmd == "lock":
        _setup_log("lock_splits")
        from .splits import lock_splits

        path = lock_splits()
        from . import protocol as P
        from .splits import load_locked_splits

        locked = load_locked_splits()
        print(f"Wrote locked splits to {path}")
        print(f"Train biopsies={locked['n_train_biopsies']} patches={locked['n_train_patches']}")
        print(f"Test biopsies={locked['n_test_biopsies']} patches={locked['n_test_patches']}")
        print(f"Test IDs: {locked['test_biopsies']}")
        print(f"GroupShuffleSplit reproduces the hold-out: {locked['gss_reproduced_holdout']}")
        print(f"Probe jobs: {len(P.PROBE_JOBS)} ({P.PROBE_MODELS} x depths {P.DEPTH_GRID})")
        print(
            f"CNN jobs appended at {len(P.PROBE_JOBS) + len(P.PROBE_JOBS_EXTENDED) + len(P.PROBE_JOBS_FILL)}+: "
            f"{P.CNN_PROBE_MODELS} ({len(P.PROBE_JOBS_CNN)} full fine-tune jobs)"
        )
        extra_start = (
            len(P.PROBE_JOBS) + len(P.PROBE_JOBS_EXTENDED)
            + len(P.PROBE_JOBS_FILL) + len(P.PROBE_JOBS_CNN)
        )
        print(
            f"Extra FM jobs appended at {extra_start}+: "
            f"{P.EXTRA_FM_PROBE_MODELS} ({len(P.PROBE_JOBS_EXTRA_FM)} last-N jobs)"
        )
        return 0

    if args.cmd == "job":
        from . import protocol as P
        from .depth_job import metrics_path, run_depth_probe

        all_jobs = P.all_probe_jobs()
        if args.index < 0 or args.index >= len(all_jobs):
            raise SystemExit(f"index {args.index} out of range 0..{len(all_jobs)-1}")
        model, depth = all_jobs[args.index]
        _setup_log(f"job_{args.index}_{model}_d{depth}")
        done = metrics_path(model, depth)
        if done.exists() and not args.force:
            import json
            from .provenance import require_current
            require_current(model, json.loads(done.read_text()))
            print(f"Skip {model} depth {depth}: {done}")
            return 0
        path = run_depth_probe(model, depth, force=args.force)
        print(f"Done {model} depth {depth}: {path}")
        return 0

    if args.cmd == "depth":
        _setup_log(f"depth_{args.model}_d{args.depth}")
        from .depth_job import run_depth_probe

        path = run_depth_probe(args.model, args.depth, force=args.force)
        print(f"Wrote {path}")
        return 0

    if args.cmd == "select":
        _setup_log("select_depth")
        from .select_depth import run_select

        summary = run_select()
        print(f"complete {summary['n_complete']}/{summary['n_expected']}")
        if summary["pending"]:
            print("pending:", ", ".join(summary["pending"]))
        for k, v in summary["selected"].items():
            print(f"{k}: last-N={v['selected_depth']} inner BA={v['mean_inner_metrics']['ba']:.4f} AURC={v['mean_inner_metrics']['aurc']:.4f}")
        return 0

    if args.cmd == "status":
        from . import protocol as P
        from .depth_job import metrics_path
        from .paths import RUN_DIR

        all_jobs = P.all_probe_jobs()
        from .eval_locked_test import test_metrics_path

        print(f"{'idx':>4} {'model':<22} {'depth':>5} {'probe':<10} {'test':<10}")
        n_done = 0
        n_test = 0
        for i, (model, depth) in enumerate(all_jobs):
            done = metrics_path(model, depth).exists()
            te = test_metrics_path(model, depth).exists()
            n_done += int(done)
            n_test += int(te)
            print(f"{i:4d} {model:<22} {depth:5d} {'done' if done else 'pending':<10} {'done' if te else 'pending':<10}")
        n_ext = len(P.PROBE_JOBS_EXTENDED)
        n_fill = len(P.PROBE_JOBS_FILL)
        n_cnn = len(P.PROBE_JOBS_CNN)
        print(
            f"\n{n_done}/{len(all_jobs)} inner probes "
            f"(core {len(P.PROBE_JOBS)} + extended {n_ext} + fill {n_fill} + cnn {n_cnn}); "
            f"{n_test}/{len(all_jobs)} locked-test evals"
        )
        for model in P.selection_models():
            sel = RUN_DIR / "hpo_logs" / model / "selected.json"
            print(f"{model}: selected={'yes' if sel.exists() else 'no'}")
        return 0

    if args.cmd == "eval-test":
        from . import protocol as P
        from .eval_locked_test import run_locked_test_eval, test_metrics_path

        all_jobs = P.all_probe_jobs()
        if args.index < 0 or args.index >= len(all_jobs):
            raise SystemExit(f"index {args.index} out of range 0..{len(all_jobs)-1}")
        model, depth = all_jobs[args.index]
        _setup_log(f"evaltest_{args.index}_{model}_d{depth}")
        done = test_metrics_path(model, depth)
        if done.exists() and not args.force:
            import json
            from .provenance import require_current
            require_current(model, json.loads(done.read_text()))
            print(f"Skip test eval {model} depth {depth}: {done}")
            return 0
        path = run_locked_test_eval(model, depth)
        print(f"Done test eval {model} depth {depth}: {path}")
        return 0

    if args.cmd == "eval-test-one":
        _setup_log(f"evaltest_{args.model}_d{args.depth}")
        from .eval_locked_test import run_locked_test_eval

        path = run_locked_test_eval(args.model, args.depth)
        print(f"Wrote {path}")
        return 0

    if args.cmd == "mc":
        from .eval_mc_dropout import mc_metrics_path, run_mc_eval, selected_transformer_jobs

        jobs = selected_transformer_jobs()
        if args.index < 0 or args.index >= len(jobs):
            raise SystemExit(f"index {args.index} out of range 0..{len(jobs)-1}")
        model, depth = jobs[args.index]
        _setup_log(f"mc_{args.index}_{model}_d{depth}")
        done = mc_metrics_path(model, depth)
        if done.exists() and not args.force:
            import json
            from .provenance import require_current
            require_current(model, json.loads(done.read_text()))
            import json as _json
            from .provenance import current_result
            existing = _json.loads(done.read_text())
            if existing.get("t_sweep") and current_result(model, existing):
                print(f"Skip MC {model} depth {depth}: {done}")
                return 0
        path = run_mc_eval(model, depth, force=args.force)
        print(f"Done MC {model} depth {depth}: {path}")
        return 0

    if args.cmd == "mc-one":
        _setup_log(f"mc_{args.model}_d{args.depth}")
        from .eval_mc_dropout import run_mc_eval

        path = run_mc_eval(args.model, args.depth, force=args.force)
        print(f"Wrote {path}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
