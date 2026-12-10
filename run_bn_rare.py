"""Reproduce the BN and rare-event experiments with uncapped AA."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "benchmarks"
FIELDS = (
    "experiment", "case", "input", "seed", "mode", "exact_tv", "status",
    "estimate", "relative_error", "samples", "partial_samples",
    "load_prep_sampling_sec", "worker_wall_time_sec", "result",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("bn", "rare-event"))
    parser.add_argument("--mode", choices=("both", "circuittv", "naive"), default="both")
    parser.add_argument("--case", help="select one case from benchmarks/jobs.csv")
    parser.add_argument("--seed", type=int, help="select one of the recorded seeds")
    parser.add_argument("--dry-run", action="store_true", help="list selected jobs without running")
    args = parser.parse_args()
    with (INPUTS / "jobs.csv").open(newline="", encoding="utf-8") as handle:
        jobs = [
            row for row in csv.DictReader(handle)
            if row["experiment"] == args.experiment
            and (args.case is None or row["case"] == args.case)
            and (args.seed is None or int(row["seed"]) == args.seed)
            and (args.mode == "both" or row["mode"] == args.mode)
        ]
    if not jobs:
        parser.error("no benchmark jobs match these options")
    for row in jobs:
        if not (INPUTS / row["input"]).is_file():
            parser.error(f"missing input: {row['input']}")
    print(f"{len(jobs)} run(s); eps=0.25, delta=1/3, 600 s worker timeout.", flush=True)
    if args.dry_run:
        for row in jobs:
            print(f"{row['case']} {row['mode']} seed={row['seed']}")
        return 0

    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    output = Path(mkdtemp(prefix=f"{args.experiment}_", dir=results))
    print(f"Results: {output}", flush=True)
    incomplete = False
    with (output / "summary.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in jobs:
            target = output / f"{row['case']}_{row['mode']}_{row['seed']}.json"
            run = subprocess.run([
                sys.executable, "-B", str(ROOT / "fpras_aa.py"),
                str(INPUTS / row["input"]), "--mode", row["mode"],
                "--seed", row["seed"], "--eps", "0.25",
                "--delta", str(1 / 3), "--output", str(target),
            ], cwd=ROOT)
            data = json.loads(target.read_text(encoding="utf-8")) if target.is_file() else {}
            status = data.get("status", "error")
            complete = status == "completed" and run.returncode == 0
            if status == "completed" and not complete:
                status = "error"
            incomplete |= not complete
            writer.writerow(dict(
                row, status=status, estimate=data["estimate"] if complete else None,
                relative_error=abs(data["estimate"] / float(row["exact_tv"]) - 1)
                if complete else None,
                samples=data["samples"] if complete else None,
                partial_samples=(data.get("partial_counts") or {}).get("total_samples"),
                load_prep_sampling_sec=(data.get("load_time_sec") or 0)
                + data["fpras_total_time_sec"] if complete else None,
                worker_wall_time_sec=data.get("worker_wall_time_sec"),
                result=target.name if target.is_file() else None,
            ))
            handle.flush()
    return int(incomplete)


if __name__ == "__main__":
    raise SystemExit(main())
