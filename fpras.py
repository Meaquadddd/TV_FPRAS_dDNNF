"""FPRAS for the TV distance between two weightings of a d-DNNF.

Implements Algorithm CircuitTV:
coupling-based importance sampling with the sandwich bound d <= D <= |OR| d.

Entry point:
    estimate = fpras(root, w1, w2, eps, delta, rng)
returns a floating-point estimate `est` such that, with probability >= 1 - delta,
    (1 - eps) d <= est <= (1 + eps) d,
where d = TV(P_{root,w1}, P_{root,w2}).

Each round draws `ceil(3G/eps^2)` samples, which is sufficient by Chebyshev's inequality to obtain a relative-error estimate with failure probability at most `1/3`. For a general failure probability `delta`, the estimator takes the median of an appropriate odd number of independent round estimates. In particular, the default setting `delta = 1/3` requires only one round.


Input contract (the normal form of the paper, Assumption 2.1):
  - root is a d-DNNF built from circuit.Lit/And/Or (fan-in 2 by construction;
    decomposability and smoothness are asserted by the constructors;
    determinism is the caller's responsibility),
  - both weight functions are strictly positive on every literal, which makes
    every node's weighted count positive (asserted by circuit.wmc_float).

CLI:
    python fpras.py benchmarks/colouring/rq1/path_20_w0.csv --eps 0.1 [--delta 0.05] [--seed 7]
"""
from __future__ import annotations

import argparse
import bisect
import csv
from fractions import Fraction
import math
import random
import statistics
import sys
import time

from circuit import Lit, And, Or, load_instance, topo_order, wmc_float

DEFAULT_DELTA = 1.0 / 3.0


# ---------------------------------------------------------------- utilities

def clamp01(x: float) -> float:
    """Clamp a value to [0,1], absorbing small floating-point roundoff."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return x


def make_choice(weights):
    """Precompute a normalized floating-point CDF for repeated sampling."""
    ws = [max(0.0, float(w)) for w in weights]
    total = math.fsum(ws)
    if not total > 0.0 or not math.isfinite(total):
        raise ValueError(f"invalid sampling weights: {weights!r}")

    cdf = []
    acc = 0.0
    for w in ws:
        acc += w / total
        cdf.append(acc)
    cdf[-1] = 1.0
    return tuple(cdf)


def sample_choice(rng: random.Random, cdf) -> int:
    """Draw an index from a CDF returned by make_choice."""
    return bisect.bisect_right(cdf, rng.random())


# ---------------------------------------------------------------- tables

class Tables:
    """Floating-point per-node WMCs, local couplings, D values, and CDFs."""

    def __init__(self, root, w1, w2):
        self.root = root
        self.order = topo_order(root)
        self.vars = tuple(sorted(root.scope))

        # Convert once at the file boundary.
        self.w1 = {literal: float(value) for literal, value in w1.items()}
        self.w2 = {literal: float(value) for literal, value in w2.items()}
        self.m1 = wmc_float(self.order, self.w1)
        self.m2 = wmc_float(self.order, self.w2)

        self.B = {}
        self.D = {}
        self.branch_choice = {}
        self.sigma_choice = {}
        self.pi_and_choice = {}
        self.pi_or_choice = {}

        for v in self.order:
            key = id(v)
            if isinstance(v, Lit):
                self.D[key] = 0.0
                continue

            if isinstance(v, And):
                Dl = self.D[id(v.l)]
                Dr = self.D[id(v.r)]
                Dv = clamp01(Dl + (1.0 - Dl) * Dr)
                self.D[key] = Dv
                if Dv > 0.0:
                    self.pi_and_choice[key] = make_choice(
                        [Dl, (1.0 - Dl) * Dr]
                    )
                continue

            p = clamp01(self.m1[id(v.l)] / self.m1[key])
            q = clamp01(self.m2[id(v.l)] / self.m2[key])
            b11 = min(p, q)
            b00 = min(1.0 - p, 1.0 - q)

            self.B[key] = {
                (1, 1): b11,
                (0, 0): b00,
                (1, 0): max(0.0, p - b11),
                (0, 1): max(0.0, q - b11),
            }

            Dl = self.D[id(v.l)]
            Dr = self.D[id(v.r)]
            Dv = clamp01(abs(p - q) + b11 * Dl + b00 * Dr)
            self.D[key] = Dv

            self.branch_choice[key] = make_choice([p, 1.0 - p])
            if Dv < 1.0:
                self.sigma_choice[key] = make_choice(
                    [b11 * (1.0 - Dl), b00 * (1.0 - Dr)]
                )
            if Dv > 0.0:
                self.pi_or_choice[key] = make_choice([
                    max(0.0, p - b11),
                    max(0.0, q - b11),
                    b11 * Dl,
                    b00 * Dr,
                ])

    def n_or(self):
        return sum(isinstance(v, Or) for v in self.order)

    def n_nodes(self):
        return len(self.order)


# ---------------------------------------------------------------- samplers

def sample_marginal(v, rng, T):
    """Sample from P_{v,w1}; only the X-marginal of the coupling is ever needed."""
    if isinstance(v, Lit):
        return {v.var: v.sign}
    if isinstance(v, And):
        tau = sample_marginal(v.l, rng, T)
        tau.update(sample_marginal(v.r, rng, T))
        return tau

    branch = sample_choice(rng, T.branch_choice[id(v)])
    return sample_marginal(v.l if branch == 0 else v.r, rng, T)


def sample_sigma(v, T, rng):
    """Sample from sigma_v = Law(X_v | X_v=Y_v)."""
    if isinstance(v, Lit):
        return {v.var: v.sign}
    if isinstance(v, And):
        tau = sample_sigma(v.l, T, rng)
        tau.update(sample_sigma(v.r, T, rng))
        return tau

    choices = T.sigma_choice.get(id(v))
    if choices is None:
        raise ValueError("sigma_v is undefined because D(v)=1")
    branch = sample_choice(rng, choices)
    return sample_sigma(v.l if branch == 0 else v.r, T, rng)


def sample_pi(v, T, rng):
    """Sample from pi_v = Law(X_v | X_v != Y_v); requires D(v)>0."""
    if not T.D[id(v)] > 0.0:
        raise ValueError("pi_v is undefined because D(v)=0")

    if isinstance(v, And):
        case = sample_choice(rng, T.pi_and_choice[id(v)])
        if case == 0:
            tau = sample_pi(v.l, T, rng)
            tau.update(sample_marginal(v.r, rng, T))
        else:
            tau = sample_sigma(v.l, T, rng)
            tau.update(sample_pi(v.r, T, rng))
        return tau

    case = sample_choice(rng, T.pi_or_choice[id(v)])
    if case == 0:
        return sample_marginal(v.l, rng, T)
    if case == 1:
        return sample_marginal(v.r, rng, T)
    return sample_pi(v.l if case == 2 else v.r, T, rng)


# ---------------------------------------------------------------- score

def point_prob_float(tau, weights, normalizer, variables):
    mass = 1.0
    for x in variables:
        mass *= weights[(x, tau[x])]
    return mass / normalizer


def eval_g(v, tau, T):
    """Floating-point agreement mass g_v(tau), with DAG memoization."""
    sat_memo = {}
    g_memo = {}

    def sat_cached(u):
        key = id(u)
        cached = sat_memo.get(key)
        if cached is not None:
            return cached

        if isinstance(u, Lit):
            ans = tau[u.var] == u.sign
        elif isinstance(u, And):
            ans = sat_cached(u.l) and sat_cached(u.r)
        else:
            ans = sat_cached(u.l) or sat_cached(u.r)
        sat_memo[key] = ans
        return ans

    def go(u):
        key = id(u)
        if key in g_memo:
            return g_memo[key]

        if isinstance(u, Lit):
            ans = 1.0
        elif isinstance(u, And):
            ans = go(u.l) * go(u.r)
        else:
            B = T.B[key]
            if sat_cached(u.l):
                ans = B[(1, 1)] * go(u.l)
            else:
                ans = B[(0, 0)] * go(u.r)
        g_memo[key] = ans
        return ans

    return go(v)


def eval_f(tau, T):
    p = point_prob_float(tau, T.w1, T.m1[id(T.root)], T.vars)
    q = point_prob_float(tau, T.w2, T.m2[id(T.root)], T.vars)
    g = eval_g(T.root, tau, T)

    numer = max(0.0, p - q)
    denom = p - g

    # p-g is nonnegative mathematically.  Absorb cancellation at float scale.
    scale = max(abs(p), abs(g), 1e-300)
    if denom <= 32.0 * math.ulp(scale):
        return 0.0 if numer <= 32.0 * math.ulp(scale) else 1.0

    return clamp01(numer / denom)


# ---------------------------------------------------------------- estimator

def median_rounds(delta=DEFAULT_DELTA, max_rounds=10001):
    """Smallest odd number of rounds whose median beats failure rate delta.

    A round fails with probability at most 1/3, so the number of failed rounds
    is dominated by Bin(k, 1/3) and the median is wrong only when at least half
    the rounds fail.  Solving that binomial tail exactly is a little tighter
    than the usual Hoeffding count 18 ln(1/delta), and agrees with it up to the
    constant.
    """
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must lie in (0,1)")

    for rounds in range(1, max_rounds + 1, 2):
        tail = Fraction(
            sum(
                math.comb(rounds, failed) * 2 ** (rounds - failed)
                for failed in range((rounds + 1) // 2, rounds + 1)
            ),
            3 ** rounds,
        )
        if float(tail) <= delta:
            return rounds
    raise ValueError(f"delta={delta} needs more than {max_rounds} rounds")


def sample_plan(n_or, eps, delta=DEFAULT_DELTA):
    """Rounds of median-of-means, and the Chebyshev samples per round.

    Var(Z) <= E[Z] = d/D(r) and the sandwich bound gives d/D(r) >= 1/G, so
    ceil(3G/eps^2) samples hold one round's failure probability to 1/3.
    """
    if not 0.0 < eps < 1.0:
        raise ValueError("eps must lie in (0,1)")
    G = max(1, n_or)
    return median_rounds(delta), math.ceil(3.0 * G / (eps * eps))


def sample_count(n_or, eps, delta=DEFAULT_DELTA):
    """Total samples drawn across all rounds."""
    rounds, per_round = sample_plan(n_or, eps, delta)
    return rounds * per_round


def round_score_sum(T, samples, rng, score_cache):
    total = 0.0
    for _ in range(samples):
        tau = sample_pi(T.root, T, rng)
        key = bytes(tau[x] for x in T.vars)
        val = score_cache.get(key)
        if val is None:
            val = eval_f(tau, T)
            score_cache[key] = val
        total += val
    return total


def fpras_from_tables(T, eps, delta, rng):
    """Median of ``rounds`` independent Chebyshev rounds, scaled by D(r).

    Every round draws the same number of samples, so the median of the score
    sums picks out the same round as the median of the means would.
    """
    root = T.root
    D = T.D[id(root)]
    if D == 0.0:
        return 0.0

    rounds, per_round = sample_plan(T.n_or(), eps, delta)
    score_cache = {}
    sums = [
        round_score_sum(T, per_round, rng, score_cache) for _ in range(rounds)
    ]
    return D * statistics.median(sums) / per_round


def fpras(root, w1, w2, eps, delta, rng):
    T = Tables(root, w1, w2)
    return fpras_from_tables(T, eps, delta, rng)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("instance", help="instance weight CSV produced by the generator")
    ap.add_argument("--eps", type=float, required=True)
    ap.add_argument("--delta", type=float, default=DEFAULT_DELTA)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root, w1, w2, _, _ = load_instance(args.instance)
    rng = random.Random(args.seed)

    t0 = time.perf_counter()
    T = Tables(root, w1, w2)
    preprocess_time = time.perf_counter() - t0

    rounds, per_round = sample_plan(T.n_or(), args.eps, args.delta)
    t0 = time.perf_counter()
    estimate = fpras_from_tables(T, args.eps, args.delta, rng)
    sampling_time = time.perf_counter() - t0

    result = {
        "estimate": estimate,
        "D": T.D[id(root)],
        "samples": rounds * per_round,
        "rounds": rounds,
        "samples_per_round": per_round,
        "n_nodes": T.n_nodes(),
        "n_or": T.n_or(),
        "delta": args.delta,
        "estimator": "fixed",
        "arithmetic": "float64",
        "fpras_preprocess_time_sec": preprocess_time,
        "fpras_sampling_time_sec": sampling_time,
        "fpras_total_time_sec": preprocess_time + sampling_time,
    }
    csv.writer(sys.stdout, lineterminator="\n").writerows(result.items())


if __name__ == "__main__":
    main()
