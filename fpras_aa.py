"""Uncapped three-stage AA mean estimation for the existing CircuitTV score.

Only the mean estimator changes: circuit loading, WMC, proposal sampling and
score evaluation are imported from the original modules without modification.
For X=f(tau), tau~pi_root, E[X]=TV/D(root); AA estimates E[X], then scales by D.
With --mode naive, reuse MCContext's tau~P score Z, whose mean is TV (scale 1).

All stages use fresh draws from one advancing RNG. This makes the independence
between the pilot and final estimate explicit where the paper reuses Z_i
indices. Stage 2 consumes two draws per pair. There is no algorithmic sample
cap. The CLI runs one subprocess with
a 600-second operational timeout; a timeout produces no completed estimate.
Float64 accuracy remains subject to the original Tables/eval_f implementation.

Example: python -B fpras_aa.py benchmarks/colouring/rq1/path_20_w0.csv --seed 42
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from fractions import Fraction
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Callable


HERE = Path(__file__).resolve().parent
TIMEOUT_SECONDS = 600


@dataclass(frozen=True)
class AAResult:
    mean: float
    stage1_samples: int
    stage2_pairs: int
    stage2_samples: int
    variance_hat: float
    stage3_samples: int
    total_samples: int


class _Sum:
    """Neumaier compensated streaming sum, using constant memory."""

    def __init__(self):
        self.total = 0.0
        self.correction = 0.0

    def add(self, value):
        updated = self.total + value
        if abs(self.total) >= abs(value):
            self.correction += (self.total - updated) + value
        else:
            self.correction += (value - updated) + self.total
        self.total = updated

    @property
    def value(self):
        return self.total + self.correction


def _validate_parameters(eps, delta):
    if not math.isfinite(eps) or not 0.0 < eps < 1.0:
        raise ValueError("eps must be finite and lie in (0,1)")
    if not math.isfinite(delta) or not 0.0 < delta < 1.0:
        raise ValueError("delta must be finite and lie in (0,1)")


def aa_constants(eps, delta):
    """Section 2.2 constants, with Stage 1's confidence allocated delta/3."""
    _validate_parameters(eps, delta)
    eta = min(0.5, math.sqrt(eps))
    stage1_threshold = (
        1.0 + (1.0 + eta) * 4.0 * (math.e - 2.0)
        * (math.log(6.0) - math.log(delta)) / (eta * eta)
    )
    # Equivalent to 2(1+sqrt(eps))(1+2sqrt(eps))
    # * (1+ln(3/2)/ln(2/delta)) * Upsilon.
    upsilon2 = (
        8.0 * (math.e - 2.0) * (1.0 + math.sqrt(eps))
        * (1.0 + 2.0 * math.sqrt(eps))
        * (math.log(3.0) - math.log(delta)) / (eps * eps)
    )
    if not (math.isfinite(stage1_threshold) and math.isfinite(upsilon2)):
        raise ValueError("AA constants exceed float64 range")
    return stage1_threshold, upsilon2


def aa_mean(draw_score: Callable[[], float], eps=0.25, delta=1.0 / 3.0, progress=None):
    """Estimate a positive mean of independent scores in [0,1], without a cap.

    The callback must draw a fresh independent score on every call. A zero
    mean must be handled by the caller before invoking this stopping algorithm.
    Stage 1 returns threshold/T (not the overshooting score sum divided by T).
    Stage 3 draws a fresh sample block after the variance pilot.
    """
    threshold, upsilon2 = aa_constants(eps, delta)
    total_samples = 0

    def report():
        if progress:
            progress({"total_samples": total_samples})

    def draw():
        nonlocal total_samples
        value = float(draw_score())
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"AA requires finite scores in [0,1], got {value!r}")
        total_samples += 1
        if progress and total_samples % 16384 == 0:
            report()
        return value

    first_sum = _Sum()
    while first_sum.value < threshold:
        first_sum.add(draw())
    first_count = total_samples
    mu_hat = threshold / first_count
    report()

    pairs = math.ceil(upsilon2 * eps / mu_hat)
    variance_sum = _Sum()
    for _ in range(pairs):
        difference = draw() - draw()
        variance_sum.add(difference * difference / 2.0)
    variance_hat = variance_sum.value / pairs
    rho_hat = max(variance_hat, eps * mu_hat)
    report()

    final_count = math.ceil(upsilon2 * rho_hat / (mu_hat * mu_hat))
    final_sum = _Sum()
    for _ in range(final_count):
        final_sum.add(draw())
    report()
    return AAResult(
        mean=final_sum.value / final_count,
        stage1_samples=first_count,
        stage2_pairs=pairs,
        stage2_samples=2 * pairs,
        variance_hat=variance_hat,
        stage3_samples=final_count,
        total_samples=total_samples,
    )


def _csv_weights_equal(instance):
    """Compare source literals exactly before accepting loaded float equality."""
    with Path(instance).open(newline="", encoding="utf-8") as handle:
        return all(
            Fraction(row[f"w1_{bit}"]) == Fraction(row[f"w2_{bit}"])
            for row in csv.DictReader(handle) for bit in ("false", "true")
        )


def estimate_instance(instance, eps, delta, seed, mode="circuittv", progress=None):
    """Reuse original CircuitTV or naive score draws; no compilation or BF."""
    from circuit import load_instance
    from fpras import Tables, eval_f, sample_pi

    aa_constants(eps, delta)
    instance = Path(instance).resolve()
    rng = random.Random(seed)
    score_cache = {}
    if mode == "naive":
        from naive_mc import MCContext
        started = time.perf_counter()
        context = MCContext(instance)
        load_seconds = None  # Original MCContext includes loading in preprocessing.
        equal_weights = all(value == 0.0 for value in context.literal_log_ratio.values())
        D, scale = None, 1.0
        n_nodes, n_or = context.n_nodes, context.n_or
        draw = lambda: context.draw_score(rng)
    elif mode == "circuittv":
        load_started = time.perf_counter()
        root, w1, w2, _, _ = load_instance(instance)
        load_seconds = time.perf_counter() - load_started
        started = time.perf_counter()
        tables = Tables(root, w1, w2)
        D = tables.D[id(root)]
        if not math.isfinite(D) or not 0.0 <= D <= 1.0:
            raise ValueError(f"invalid disagreement probability D={D!r}")
        scale = D
        equal_weights = w1 == w2
        n_nodes, n_or = tables.n_nodes(), tables.n_or()

        def draw():
            tau = sample_pi(root, tables, rng)
            key = bytes(tau[x] for x in tables.vars)
            if key not in score_cache:
                score_cache[key] = eval_f(tau, tables)
            return score_cache[key]
    else:
        raise ValueError(f"unknown score mode {mode!r}")
    # Avoid silently accepting an under-resolved zero from the original float
    # recurrence. Loader equality concerns float64 weights; unequal source
    # rationals may round equal, so reject that collapse before short-circuiting.
    if equal_weights and not _csv_weights_equal(instance):
        raise ArithmeticError("source weights differ but round equal in float64; zero unresolved")
    if D == 0.0 and not equal_weights:
        raise ArithmeticError("D rounded to zero for unequal loaded weights; zero unresolved")
    preprocess_seconds = time.perf_counter() - started

    started = time.perf_counter()
    aa = aa_mean(draw, eps, delta, progress) if not equal_weights else None
    sampling_seconds = time.perf_counter() - started
    return {
        "status": "completed",
        "estimator": f"{mode}_AA_section_2.2_fresh_stages",
        "mode": mode,
        "estimate": scale * aa.mean if aa else 0.0,
        "D": D,
        "eps": eps,
        "delta": delta,
        "seed": seed,
        "samples": aa.total_samples if aa else 0,
        "aa": {
            "stage1_samples": aa.stage1_samples,
            "stage2_samples": aa.stage2_samples,
            "stage3_samples": aa.stage3_samples,
        } if aa else None,
        "n_nodes": n_nodes,
        "n_or": n_or,
        "load_time_sec": load_seconds,
        "fpras_preprocess_time_sec": preprocess_seconds,
        "fpras_sampling_time_sec": sampling_seconds,
        "fpras_total_time_sec": preprocess_seconds + sampling_seconds,
        "instance_path": str(instance),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("instance", type=Path)
    parser.add_argument("--eps", type=float, default=0.25)
    parser.add_argument("--delta", type=float, default=1.0 / 3.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=("circuittv", "naive"), default="circuittv")
    parser.add_argument("--output", type=Path, help="new JSON file under results")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    aa_constants(args.eps, args.delta)
    if args.worker:
        def progress(record):
            print(json.dumps({"progress": record}), flush=True)
        print(json.dumps(estimate_instance(args.instance, args.eps, args.delta, args.seed, args.mode, progress), allow_nan=False))
        return

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = (args.output or HERE / "results" / f"aa_{stamp}" / f"{args.instance.stem}.json").resolve()
    output.relative_to((HERE / "results").resolve())
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    command = [
        sys.executable, "-B", str(Path(__file__).resolve()), str(args.instance.resolve()),
        "--eps", str(args.eps), "--delta", str(args.delta), "--seed", str(args.seed), "--mode", args.mode, "--worker",
    ]
    started = time.perf_counter()
    try:
        run = subprocess.run(command, capture_output=True, text=True, timeout=TIMEOUT_SECONDS)
        if run.returncode:
            record = {"status": "error", "stderr": run.stderr, "returncode": run.returncode}
        else:
            record = json.loads(run.stdout.splitlines()[-1])
    except subprocess.TimeoutExpired as exc:
        partial = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        last_progress = None
        for line in partial.splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue  # The timeout may interrupt the final progress line.
            if "progress" in item:
                last_progress = item["progress"]
        record = {"status": "timeout", "estimate": None,
                  "partial_counts": last_progress}
    record.update({
        "timeout_sec": TIMEOUT_SECONDS,
        "worker_wall_time_sec": time.perf_counter() - started,
        "mode": args.mode, "eps": args.eps, "delta": args.delta, "seed": args.seed,
        "instance_path": str(args.instance.resolve()),
    })
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"status": record["status"], "output": str(output)}))
    if record["status"] != "completed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
