"""Train and test the gates-only GRU (docs/PLAN_fix_2026-12-30.md) under the watchdog.

    /opt/anaconda3/bin/python scripts/fair_fix.py [jobs at once, default 3]

Safe to stop and start again. The test split is never opened.
"""

import json
import subprocess
import sys

from fair_overnight import MAX_JOBS, REPO, job

OUT = "runs/fair-fix-2026-12-30"
RUNS = [("time_gru_gates", "0.003", False), ("time_gru_gates", "0.01", False), ("time_gru_gates", "0.01", True),
        ("time_gru_candidate", "0.01", False), ("time_gru_gates", "0.003", True), ("time_gru_candidate", "0.003", False),
        ("time_gru_gates", "0.001", False), ("time_gru_gates", "0.0003", False)]


def shift(runs, out):
    if not (REPO / out).exists():
        subprocess.run([sys.executable, "-m", "src.train.rate_shift", "--runs", runs, "--split", "phase3",
                        "--threads", "4", "--out", out], cwd=REPO, check=True)


def main():
    (REPO / OUT / "logs").mkdir(parents=True, exist_ok=True)
    jobs = []
    for arm, rate, augment in RUNS:
        folder, name = f"{OUT}/lr{rate}", arm + ("_aug" if augment else "")
        entry = job(f"{name} {rate}", "src.train.packets",
                    ["--arm", arm, "--split", "phase3", "--lr", rate, "--threads", "1", "--resume", "--out", folder,
                     *(["--drop-augment", "0.9"] if augment else [])], f"{folder}/{name}/results.json", f"{folder}/{name}")
        entry["log"] = f"{OUT}/logs/{name}_{rate}.log"
        jobs.append(entry)
    jobs_file = REPO / OUT / "jobs.json"
    jobs_file.write_text(json.dumps({"max_jobs": MAX_JOBS, "jobs": jobs}, indent=1) + "\n")
    subprocess.run([sys.executable, "-u", "scripts/watchdog.py", str(jobs_file)], cwd=REPO, check=True)
    states = {n: j["state"] for n, j in json.loads(jobs_file.with_name("watchdog_status.json").read_text())["jobs"].items()}
    left = [n for n, s in states.items() if s not in ("done", "diverged")]
    if left:
        print("Not finished:", ", ".join(left), "\nRun this script again to continue.")
        return
    for rate in ("0.0003", "0.001", "0.003", "0.01"):
        shift(f"{OUT}/lr{rate}", f"{OUT}/rate_shift_lr{rate}.json")
        shift(f"runs/phase3-2026-11-24/lr{rate}", f"{OUT}/rate_shift_standard_lr{rate}.json")
    print("All training and tests are finished.")


if __name__ == "__main__":
    main()
