"""Command line of the few-shot study.

    python -m fewshot lock
    python -m fewshot job --index 0
    python -m fewshot status
    python -m fewshot summarize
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
    parser = argparse.ArgumentParser(description="Few-shot evaluation of frozen encoder features")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("lock", help="Copy the benchmark 12-biopsy hold-out into the few-shot configs")
    p_job = sub.add_parser("job", help="Extract + evaluate one model in FEWSHOT_MODELS")
    p_job.add_argument("--index", type=int, required=True)
    p_model = sub.add_parser("model", help="Extract + evaluate one model by key")
    p_model.add_argument("--model", required=True)
    sub.add_parser("status", help="Print embedding/metrics completion")
    sub.add_parser("summarize", help="Write the mean tables")
    args = parser.parse_args(argv)

    if args.cmd == "lock":
        _setup_log("lock_splits")
        from .splits import lock_splits, load_locked

        path = lock_splits()
        locked = load_locked()
        print(f"Wrote {path}")
        print(f"Train biopsies={locked['n_train_biopsies']} (pos={locked['train_biopsy_pos']} neg={locked['train_biopsy_neg']})")
        print(f"Test biopsies={locked['n_test_biopsies']} IDs={locked['test_biopsies']}")
        print(f"biopsy-shot k={locked['biopsy_k']}  patch-shot k={locked['patch_k']}  seeds={len(locked['shot_seeds'])}")
        return 0

    if args.cmd == "job":
        from . import protocol as P
        from .job import run_model
        from .paths import metrics_path

        if args.index < 0 or args.index >= len(P.JOBS):
            raise SystemExit(f"index {args.index} out of range 0..{len(P.JOBS)-1}")
        model = P.JOBS[args.index]
        _setup_log(f"job_{args.index}_{model}")
        done = metrics_path(model)
        if done.exists():
            print(f"Skip {model}: {done}")
            return 0
        path = run_model(model)
        print(f"Done {model}: {path}")
        return 0

    if args.cmd == "model":
        _setup_log(f"model_{args.model}")
        from .job import run_model

        path = run_model(args.model)
        print(f"Wrote {path}")
        return 0

    if args.cmd == "status":
        from . import protocol as P
        from .paths import embedding_path, metrics_path

        print(f"{'idx':>4} {'model':<22} {'embed':<10} {'metrics':<10}")
        n_e = n_m = 0
        for i, model in enumerate(P.JOBS):
            e = embedding_path(model).exists()
            m = metrics_path(model).exists()
            n_e += int(e)
            n_m += int(m)
            print(f"{i:4d} {model:<22} {'yes' if e else 'no':<10} {'yes' if m else 'no':<10}")
        print(f"\nembeddings {n_e}/{len(P.JOBS)}  metrics {n_m}/{len(P.JOBS)}")
        return 0

    if args.cmd == "summarize":
        _setup_log("summarize")
        from .summarize import run_summarize

        s = run_summarize()
        print(f"models {s['n_models']}/{s.get('n_expected', 0)}  rows={s['n_rows']}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
