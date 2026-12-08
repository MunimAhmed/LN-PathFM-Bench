#!/usr/bin/env python3
"""Submit every planned input-resolution run that has no result as one throttled job array.

The planned runs are resolution.run_res.in_plan(): best development fold, reduced model set, 384 and 512 px.
Tasks are ordered by arm (R2, R1, C1, C2, C3, C4, E2, E1); the job indices go to a plan file read by
scripts/resolution_task.sh. Needs the data variants (scripts/resolution_prepare.sh) and the benchmark depth
selection.

    python scripts/submit_resolution.py [--throttle 3] [--dry-run]
"""
import argparse
import datetime as dt
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "analysis")]
from core.paths import study_dirs  # noqa: E402
from resolution.run_res import in_plan, is_done, jobs  # noqa: E402

JOBS = study_dirs("resolution")[0] / "jobs"
ORDER = ("R2", "R1", "C1", "C2", "C3", "C4", "E2", "E1")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--throttle", type=int, default=3, help="maximum GPUs used at once")
    ap.add_argument("--exclude", type=int, nargs="*", default=[], help="job indices already running")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    J = jobs()
    todo = [i for i, j in enumerate(J) if in_plan(j) and not is_done(j) and i not in a.exclude]
    todo.sort(key=lambda i: (ORDER.index(J[i]["arm"]), i))
    for i in todo:
        print(i, J[i])
    if not todo or a.dry_run:
        return
    JOBS.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs/resolution").mkdir(parents=True, exist_ok=True)
    plan = JOBS / f"plan_{dt.datetime.now().strftime('%Y%m%dT%H%M%S')}.txt"
    plan.write_text("\n".join(map(str, todo)) + "\n")
    cmd = ["sbatch", "--parsable", f"--array=0-{len(todo) - 1}%{a.throttle}", "-J", "resolution",
           "--gres=gpu:1", "--mem=48G", "-c", "5", "--time=10-00:00:00", "--requeue",
           "-o", str(ROOT / "logs/resolution/%x_%A_%a.log"), str(ROOT / "scripts/resolution_task.sh"), str(plan)]
    jid = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    with (JOBS / "JOB_IDS.csv").open("a") as fh:
        fh.write(f"{jid},{dt.datetime.now().isoformat(timespec='seconds')},plan:{plan.name},{len(todo)},{a.throttle}\n")
    print("submitted", jid, "plan", plan)


if __name__ == "__main__":
    main()
