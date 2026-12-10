"""Self-contained checks for the d4 adapter and the CircuitTV estimator.

Runs without d4, cnfgen, or a generated corpus: circuits are either built by
hand or parsed from d4-format text embedded below, and ground truth comes from
enumerating the support.

    python test_circuittv.py
"""
from __future__ import annotations

import itertools
import math
import random
import sys
import tempfile
from pathlib import Path

from circuit import And, Lit, Or, load_d4, topo_order, wmc_float
from fpras_aa import aa_mean

from fpras import (
    DEFAULT_DELTA,
    Tables,
    eval_f,
    fpras_from_tables,
    median_rounds,
    sample_count,
    sample_pi,
    sample_plan,
)


# ---------------------------------------------------------------- helpers

def exact_tv(root, w1, w2, n_vars):
    """TV distance by enumerating every assignment; small instances only."""
    order = topo_order(root)
    z1 = wmc_float(order, w1)[id(root)]
    z2 = wmc_float(order, w2)[id(root)]

    total = 0.0
    for bits in itertools.product((0, 1), repeat=n_vars):
        tau = dict(enumerate(bits))
        if not root.sat(tau):
            continue
        p = math.prod(w1[(x, tau[x])] for x in range(n_vars)) / z1
        q = math.prod(w2[(x, tau[x])] for x in range(n_vars)) / z2
        total += abs(p - q)
    return 0.5 * total


def bernoulli(n_vars, probabilities):
    return {
        (x, bit): (probabilities[x] if bit else 1.0 - probabilities[x])
        for x in range(n_vars)
        for bit in (0, 1)
    }


def exactly_one(variables):
    """Smooth, deterministic, decomposable encoding of a one-hot constraint."""
    terms = []
    for chosen in variables:
        node = None
        for var in variables:
            leaf = Lit(var, 1 if var == chosen else 0)
            node = leaf if node is None else And(node, leaf)
        terms.append(node)
    out = terms[0]
    for term in terms[1:]:
        out = Or(out, term)
    return out


CHECKS = []


def check(fn):
    CHECKS.append(fn)
    return fn


# ---------------------------------------------------------------- circuits

def chain_circuit(n_vars):
    """OR over one-hot blocks glued by AND: several OR nodes, modest support."""
    node = exactly_one([0, 1])
    for start in range(2, n_vars - 1, 2):
        node = And(node, exactly_one([start, start + 1]))
    if n_vars % 2:
        node = And(node, Or(Lit(n_vars - 1, 1), Lit(n_vars - 1, 0)))
    return node


# ---------------------------------------------------------------- checks

@check
def test_adapter_parses_d4_format():
    """A hand-written d4 file must load, smooth, and keep its models."""
    tautology_on_x1 = "o 1 0\nt 2 0\n1 2 1 0\n1 2 -1 0\n"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tiny.nnf"
        path.write_text(tautology_on_x1, encoding="utf-8")
        root = load_d4(path, n_vars=2)

    assert root is not None, "adapter returned an unsatisfiable circuit"
    assert root.scope == frozenset({0, 1}), f"root scope {root.scope} is not smooth"
    models = [
        bits for bits in itertools.product((0, 1), repeat=2)
        if root.sat(dict(enumerate(bits)))
    ]
    assert len(models) == 4, f"expected 4 models, got {len(models)}"


@check
def test_adapter_rejects_malformed_input():
    bad = [
        ("o 1 0\nt 2 0\n1 2 1\n", "line must end in 0"),
        ("o 1 0\nt 3 0\n1 3 1 0\n", "consecutive"),
        ("o 1 0\nt 2 0\n1 2 9 0\n", "outside"),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        for index, (text, fragment) in enumerate(bad):
            path = Path(tmp) / f"bad{index}.nnf"
            path.write_text(text, encoding="utf-8")
            try:
                load_d4(path, n_vars=2)
            except ValueError as exc:
                assert fragment in str(exc), f"wrong error for case {index}: {exc}"
            else:
                raise AssertionError(f"case {index} should have been rejected")


@check
def test_zero_distance_gives_exact_zero():
    """Identical weights must produce D = 0 and an exact zero estimate."""
    n_vars = 6
    root = chain_circuit(n_vars)
    w = bernoulli(n_vars, [0.3, 0.7, 0.45, 0.55, 0.2, 0.8])
    tables = Tables(root, w, w)
    assert tables.D[id(root)] == 0.0, tables.D[id(root)]
    assert fpras_from_tables(tables, 0.3, DEFAULT_DELTA, random.Random(0)) == 0.0


@check
def test_sandwich_bound_holds():
    """d <= D <= |OR| d on every random instance."""
    rng = random.Random(11)
    for trial in range(12):
        n_vars = 6
        root = chain_circuit(n_vars)
        p1 = [rng.uniform(0.1, 0.9) for _ in range(n_vars)]
        p2 = [min(0.9, max(0.1, p + rng.uniform(-0.2, 0.2))) for p in p1]
        w1, w2 = bernoulli(n_vars, p1), bernoulli(n_vars, p2)

        tables = Tables(root, w1, w2)
        D = tables.D[id(root)]
        d = exact_tv(root, w1, w2, n_vars)
        G = max(1, tables.n_or())

        assert d <= D + 1e-12, f"trial {trial}: d={d} exceeds D={D}"
        assert D <= G * d + 1e-12, f"trial {trial}: D={D} exceeds {G}*d={G * d}"


@check
def test_score_is_bounded():
    """f(tau) must lie in [0,1] on samples drawn from pi_r."""
    n_vars = 6
    root = chain_circuit(n_vars)
    w1 = bernoulli(n_vars, [0.2, 0.8, 0.35, 0.65, 0.15, 0.85])
    w2 = bernoulli(n_vars, [0.25, 0.75, 0.4, 0.6, 0.2, 0.8])
    tables = Tables(root, w1, w2)

    rng = random.Random(3)
    for _ in range(500):
        value = eval_f(sample_pi(root, tables, rng), tables)
        assert 0.0 <= value <= 1.0, f"score {value} outside [0,1]"


@check
def test_estimate_matches_enumeration():
    """The estimate must land within eps of exact TV on most seeds."""
    n_vars = 6
    root = chain_circuit(n_vars)
    w1 = bernoulli(n_vars, [0.2, 0.8, 0.35, 0.65, 0.15, 0.85])
    w2 = bernoulli(n_vars, [0.3, 0.7, 0.45, 0.55, 0.25, 0.75])

    d = exact_tv(root, w1, w2, n_vars)
    assert d > 0.0, "the test instance must have positive distance"

    eps = 0.2
    trials = 25
    within = 0
    for seed in range(trials):
        estimate = fpras_from_tables(
            Tables(root, w1, w2), eps, DEFAULT_DELTA, random.Random(seed)
        )
        if abs(estimate - d) <= eps * d:
            within += 1

    guaranteed_success_rate = 2.0 / 3.0
    assert within >= guaranteed_success_rate * trials, (
        f"only {within}/{trials} runs landed within eps of d={d}"
    )


@check
def test_sample_count_matches_chebyshev():
    assert sample_count(0, 0.5) == math.ceil(3.0 / 0.25)
    assert sample_count(7, 0.5) == math.ceil(3.0 * 7 / 0.25)
    for bad in (0.0, 1.0, -0.5):
        try:
            sample_count(3, bad)
        except ValueError:
            continue
        raise AssertionError(f"eps={bad} should have been rejected")


@check
def test_default_delta_is_a_single_round():
    """delta=1/3 must stay one Chebyshev round, as the committed results were."""
    rounds, per_round = sample_plan(50, 0.25, DEFAULT_DELTA)
    assert rounds == 1, f"default delta took {rounds} rounds"
    assert per_round == math.ceil(3.0 * 50 / 0.0625), per_round


@check
def test_median_rounds_beat_the_binomial_tail():
    """Every count must actually drive Pr[>= half the rounds fail] below delta."""
    for delta in (1 / 3, 0.3, 0.2, 0.1, 0.05, 0.01, 1e-4):
        rounds = median_rounds(delta)
        assert rounds % 2 == 1, f"delta={delta} gave an even {rounds}"

        tail = sum(
            math.comb(rounds, failed) * (1 / 3) ** failed * (2 / 3) ** (rounds - failed)
            for failed in range((rounds + 1) // 2, rounds + 1)
        )
        assert tail <= delta * (1 + 1e-9), f"delta={delta}: tail {tail} too large"

        if rounds > 1:
            weaker = sum(
                math.comb(rounds - 2, failed)
                * (1 / 3) ** failed
                * (2 / 3) ** (rounds - 2 - failed)
                for failed in range((rounds - 1) // 2, rounds - 1)
            )
            assert weaker > delta, f"delta={delta}: {rounds} rounds is not minimal"

    for bad in (0.0, 1.0, -0.5):
        try:
            median_rounds(bad)
        except ValueError:
            continue
        raise AssertionError(f"delta={bad} should have been rejected")


@check
def test_smaller_delta_costs_more_and_holds_accuracy():
    """Tightening delta must raise the budget and must not lose accuracy."""
    n_vars = 6
    root = chain_circuit(n_vars)
    w1 = bernoulli(n_vars, [0.2, 0.8, 0.35, 0.65, 0.15, 0.85])
    w2 = bernoulli(n_vars, [0.3, 0.7, 0.45, 0.55, 0.25, 0.75])
    d = exact_tv(root, w1, w2, n_vars)

    budgets = [sample_count(20, 0.25, delta) for delta in (1 / 3, 0.1, 0.01)]
    assert budgets[0] < budgets[1] < budgets[2], budgets

    eps, delta = 0.2, 0.05
    trials = 20
    within = sum(
        abs(
            fpras_from_tables(
                Tables(root, w1, w2), eps, delta, random.Random(seed)
            )
            - d
        )
        <= eps * d
        for seed in range(trials)
    )
    assert within >= (1 - 3 * delta) * trials, (
        f"only {within}/{trials} runs landed within eps at delta={delta}"
    )


@check
def test_aa_constant_score():
    result = aa_mean(lambda: 0.4, eps=0.25, delta=1 / 3)
    assert math.isclose(result.mean, 0.4)
    assert result.variance_hat == 0.0
    assert result.stage2_samples == 2 * result.stage2_pairs
    assert result.total_samples == (
        result.stage1_samples + result.stage2_samples + result.stage3_samples
    )


# ---------------------------------------------------------------- runner

def main():
    failures = 0
    for fn in CHECKS:
        try:
            fn()
        except AssertionError as exc:
            failures += 1
            print(f"FAIL {fn.__name__}: {exc}")
        except Exception as exc:
            failures += 1
            print(f"ERROR {fn.__name__}: {type(exc).__name__}: {exc}")
        else:
            print(f"ok   {fn.__name__}")

    print(f"\n{len(CHECKS) - failures}/{len(CHECKS)} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
