"""Run the science fair tests and training (docs/RESEARCH_QUESTION.md) under the watchdog.

    /opt/anaconda3/bin/python scripts/fair_overnight.py [jobs at once, default 3]

Safe to stop with Ctrl-C and start again: finished jobs are skipped and training resumes
from its last epoch. The test split is never opened.
"""

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = "runs/fair-2026-12-26"
RATES = ("0.0003", "0.001", "0.003", "0.01")
ARMS = ("time_mmcfc_const", "time_cfc", "time_lstm_const", "time_gru_const")    # slowest first
MAX_JOBS = int(sys.argv[1]) if len(sys.argv) > 1 else 3      # jobs at once, about 1.9 GB each


def job(name, module, arguments, done, watch):
    return {"name": name, "cwd": str(REPO), "cmd": [sys.executable, "-u", "-m", module, *arguments],
            "done": done, "watch": watch, "log": f"{OUT}/logs/{name.replace(' ', '_')}.log"}


def main():
    (REPO / OUT / "logs").mkdir(parents=True, exist_ok=True)
    jobs = [job(f"paths {m}", "src.train.gap_paths", ["--model", m, "--out", f"{OUT}/gap_paths_{m}.json"],
                f"{OUT}/gap_paths_{m}.json", f"{OUT}/logs") for m in ("mmcfc", "lstm", "gru")]
    jobs.append(job("rate check 0.003", "src.train.rate_shift",
                    ["--runs", "runs/phase3-2026-11-24/lr0.003", "--split", "phase3", "--threads", "1",
                     "--out", f"{OUT}/rate_check_0.003.json"], f"{OUT}/rate_check_0.003.json", f"{OUT}/logs"))
    for arm in ARMS:
        for rate in RATES:
            folder = f"{OUT}/lr{rate}"
            jobs.append(job(f"{arm} {rate}", "src.train.packets",
                            ["--arm", arm, "--split", "phase3", "--lr", rate, "--threads", "1", "--resume", "--out", folder],
                            f"{folder}/{arm}/results.json", f"{folder}/{arm}"))
    jobs_file = REPO / OUT / "jobs.json"
    jobs_file.write_text(json.dumps({"max_jobs": MAX_JOBS, "jobs": jobs}, indent=1) + "\n")
    subprocess.run([sys.executable, "-u", "scripts/watchdog.py", str(jobs_file)], cwd=REPO, check=True)
    states = {n: j["state"] for n, j in json.loads((jobs_file.with_name("watchdog_status.json")).read_text())["jobs"].items()}
    left = [n for n, s in states.items() if s not in ("done", "diverged")]
    if left:
        print("Not finished:", ", ".join(left), "\nRun this script again to continue.")
        return
    for rate in RATES:      # packet deletion on the new models, once each rate's training is complete
        out = REPO / OUT / f"rate_shift_lr{rate}.json"
        if not out.exists():
            subprocess.run([sys.executable, "-m", "src.train.rate_shift", "--runs", f"{OUT}/lr{rate}", "--split", "phase3",
                            "--threads", "4", "--out", str(out)], cwd=REPO, check=True)
    print("All tests and training are finished.")


if __name__ == "__main__":
    main()
