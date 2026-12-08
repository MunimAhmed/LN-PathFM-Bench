#!/usr/bin/env python3
"""Duplicate-safe, throttled submission of the adaptation study.

A task (fm, method, fold) is submitted only if its result JSON does not exist and it is
not listed in the manifest of a job that is still queued or running. Every submission
writes runs/adaptation/jobs/manifest_<jobid>.tsv and appends to jobs/JOB_IDS.csv.

Partial fine-tuning is submitted only after depth_selection.json uses the dev-only
"max BA, shallowest tie" rule (docs/protocol/addendum_3_selection_rule.md) over the complete grid. A selected
depth equal to 0 or to n_blocks is not rerun: it is the frozen or full run itself and
is recorded as an alias in jobs/partial_aliases.json.

    python scripts/submit_adaptation.py --methods frozen full layernorm lora dora [--throttle 8] [--after JOBID] [--dry-run]
    python scripts/submit_adaptation.py --methods partial
    python scripts/submit_adaptation.py --smoke --folds 1 --methods lora dora layernorm full
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import getpass
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "analysis")]
from core.paths import study_dirs  # noqa: E402

BENCH = study_dirs("adaptation")[0]
JOBS = BENCH / "jobs"
SEL = study_dirs("benchmark")[0] / "hpo_logs/depth_selection.json"
CONFIGS = ROOT / "analysis/adaptation/configs"
FMS = ("uni2", "virchow2", "hoptimus", "prov_gigapath", "midnight", "gpfm", "mstar",
       "phikon", "hibou", "conch", "glopath")
N_BLOCKS = {"uni2": 24, "virchow2": 32, "hoptimus": 40, "prov_gigapath": 40, "midnight": 40, "gpfm": 24,
            "mstar": 24, "phikon": 24, "hibou": 24, "conch": 12, "glopath": 12}
GIANTS = {"hoptimus", "prov_gigapath", "midnight"}  # full fine-tuning runs out of memory at micro-batch 32 (addendum 2, B)
# Out of memory at micro-batch 32 in the GPU smoke test (V100, 32 GB): these start at micro-batch 8.
KNOWN_OOM_32 = {("hoptimus", "lora"), ("midnight", "lora"), ("uni2", "dora"), ("virchow2", "dora"),
                ("hoptimus", "dora"), ("prov_gigapath", "dora"), ("midnight", "dora")}


BEST_FOLD = {fm: int(v["best_fold"]) for fm, v in
             json.loads((CONFIGS / "best_fold.json").read_text())["fms"].items()}


def live_jobs() -> set[str]:
    out = subprocess.run(["squeue", "-h", "-u", getpass.getuser(), "-o", "%F"], capture_output=True, text=True, check=True).stdout
    return {l.strip() for l in out.split() if l.strip()}


def queued_tasks() -> set[tuple]:
    live = live_jobs()
    busy = set()
    for m in JOBS.glob("manifest_*.tsv"):
        if m.stem.split("_", 1)[1] in live:
            for line in m.read_text().split("\n"):
                if line.strip():
                    f = line.split()
                    busy.add((f[0], f[1], int(f[2]), len(f) > 4))
    return busy


def partial_depths() -> dict:
    sel = json.loads(SEL.read_text())
    pending_fm = [x for x in sel.get("pending", []) if x.split(":")[0] in FMS]
    if pending_fm:  # only the 11 FMs matter here (supplementary supervised ViTs may still be pending)
        sys.exit(f"partial: FM depth probes incomplete: {pending_fm[:5]}; rerun `python -m benchmark select` first")
    depths = {}
    for fm in FMS:
        s = sel["selected"][fm]
        if "are ties" not in s["selection_rule"]:
            sys.exit(f"partial: {fm} selection does not use the protocol rule; rerun `python -m benchmark select` first")
        depths[fm] = int(s["selected_depth"])
    return depths


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--fms", nargs="+", default=list(FMS))
    ap.add_argument("--folds", nargs="+", type=int, default=None,
                    help="default: each FM's best development fold (analysis/adaptation/configs/best_fold.json)")
    ap.add_argument("--throttle", type=int, default=16, help="maximum tasks running at once")
    ap.add_argument("--after", nargs="+", default=[], help="start only after these jobs end (afterany)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--time", default="24:00:00")
    ap.add_argument("--exclude", default="", help="nodes to avoid")
    ap.add_argument("--micro-batch", type=int, default=None,
                    help="force one micro-batch for every task (e.g. 8); default: 32, or 8 where the GPU smoke "
                         "test ran out of memory (the setting used for the reported results)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    JOBS.mkdir(parents=True, exist_ok=True)
    busy = queued_tasks()
    depths = partial_depths() if "partial" in a.methods else {}
    aliases, tasks = {}, []
    for method in a.methods:
        for fm in a.fms:
            if method == "partial" and depths[fm] in (0, N_BLOCKS[fm]):
                aliases[fm] = {"selected_depth": depths[fm], "alias_of": "frozen" if depths[fm] == 0 else "full"}
                continue
            for fold in (a.folds or [BEST_FOLD[fm]]):
                res = BENCH / "runs" / fm / method / f"fold{fold}{'_smoke' if a.smoke else ''}.json"
                if res.exists() or (fm, method, fold, a.smoke) in busy:
                    continue
                micro = a.micro_batch or (8 if ((fm, method) in KNOWN_OOM_32 or (fm in GIANTS and (method == "full" or (method == "partial" and depths[fm] >= 20)))) else 32)
                tasks.append((fm, method, fold, micro))
    if aliases:
        p = JOBS / "partial_aliases.json"
        prev = json.loads(p.read_text()) if p.exists() else {}
        prev.update(aliases); p.write_text(json.dumps(prev, indent=2))
        print("partial aliases (not rerun):", aliases)
    if not tasks:
        print("nothing to submit"); return
    body = "\n".join(f"{fm} {m} {k} {mb}" + (" smoke" if a.smoke else "") for fm, m, k, mb in tasks) + "\n"
    cmd = ["sbatch", "--parsable", f"--array=0-{len(tasks) - 1}%{a.throttle}", "-J",
           "adaptation_smoke" if a.smoke else "adaptation", "--gres=gpu:1", "--mem=28G", "-c", "4", f"--time={'01:00:00' if a.smoke else a.time}",
           "-o", str(ROOT / "logs/adaptation/%x_%A_%a.log")]
    if a.exclude:
        cmd.append(f"--exclude={a.exclude}")
    if a.after:
        cmd.append("--dependency=afterany:" + ":".join(a.after))
    stamp = dt.datetime.now().strftime("%Y%m%dT%H%M%S%f")
    src = JOBS / f"tasks_{stamp}.tsv"
    print(f"{len(tasks)} tasks:", ", ".join(f"{fm}/{m}/f{k}" for fm, m, k, _ in tasks))
    cmd += [str(ROOT / "scripts/adaptation_task.sh"), str(src)]
    if a.dry_run:
        print("DRY:", " ".join(cmd)); return
    src.write_text(body)
    (ROOT / "logs/adaptation").mkdir(parents=True, exist_ok=True)
    jid = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip().split(";")[0]
    final = JOBS / f"manifest_{jid}.tsv"
    final.symlink_to(src.name)
    with (JOBS / "JOB_IDS.csv").open("a", newline="") as fh:
        w = csv.writer(fh)
        if fh.tell() == 0:
            w.writerow(["job_id", "submitted", "n_tasks", "throttle", "smoke", "methods", "manifest"])
        w.writerow([jid, dt.datetime.now().isoformat(timespec="seconds"), len(tasks), a.throttle, a.smoke,
                    " ".join(a.methods), final.name])
    print("submitted", jid, "->", final)


if __name__ == "__main__":
    main()
