#!/usr/bin/env python3
"""Submit the data-efficiency tasks that have no result and are not queued or running.

Run it once for the whole study and again later to retry tasks that failed, timed out or were cancelled;
existing results are never rerun. Needs the subsets written by `python -m data_efficiency.run_de lock`.

    python scripts/submit_data_efficiency.py [--dry-run] [--throttle 12]
"""
import argparse
import datetime as dt
import getpass
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "analysis")]
from core.paths import study_dirs  # noqa: E402
from data_efficiency.run_de import jobs, paths  # noqa: E402

LOG = study_dirs("data_efficiency")[0] / "jobs/JOB_IDS.csv"


def live_indices() -> set[int]:
    """Array indices of data-efficiency jobs that are pending or running."""
    out = subprocess.run(["squeue", "-h", "-u", getpass.getuser(), "-r", "-n", "data_efficiency", "-o", "%i"],
                         capture_output=True, text=True, check=True).stdout
    live = set()
    for tok in out.split():
        m = re.match(r"\d+_(\d+)$", tok)
        if m:
            live.add(int(m.group(1)))
    return live


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--throttle", type=int, default=12, help="maximum tasks running at once")
    a = ap.parse_args()
    live = live_indices()
    todo = [i for i, j in enumerate(jobs()) if not paths(*j)[0].exists() and i not in live]
    print(f"{len(todo)} tasks to submit ({len(live)} queued/running)")
    if not todo or a.dry_run:
        print(",".join(map(str, todo[:50])) + (" ..." if len(todo) > 50 else "")); return
    (ROOT / "logs/data_efficiency").mkdir(parents=True, exist_ok=True)
    cmd = ["sbatch", "--parsable", f"--array={','.join(map(str, todo))}%{a.throttle}", "-J", "data_efficiency",
           "--gres=gpu:1", "--mem=18G", "-c", "3", "--time=04:00:00", "--requeue",
           "-o", str(ROOT / "logs/data_efficiency/%x_%A_%a.log"), str(ROOT / "scripts/data_efficiency_task.sh")]
    jid = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as fh:
        fh.write(f"{jid},{dt.datetime.now().isoformat(timespec='seconds')},{len(todo)},{a.throttle}\n")
    print("submitted", jid)


if __name__ == "__main__":
    main()
