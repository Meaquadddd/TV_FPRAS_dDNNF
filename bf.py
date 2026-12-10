"""Compute TV exactly by enumeration.

Two modes are available:
  support  enumerate satisfying assignments represented by the d-DNNF;
  semantic enumerate the natural objects for the built-in benchmark families.

The support mode is the recommended exact baseline for an already compiled
circuit.  It avoids the artificial 2^(3|V|) cost caused by the one-hot Boolean
encoding of 3-colouring.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time

from circuit import And, Lit, load_instance, topo_order, wmc_float


def compensated_add(total: float, correction: float, value: float):
    """Neumaier compensated summation step."""
    updated = total + value
    if abs(total) >= abs(value):
        correction += (total - updated) + value
    else:
        correction += (value - updated) + total
    return updated, correction


def brute_force_support(path: str):
    """Stream the d-DNNF support without materialising the root model set."""
    root, w1, w2, _, _ = load_instance(path)
    order = topo_order(root)

    t0 = time.perf_counter()
    m1 = wmc_float(order, w1)
    m2 = wmc_float(order, w2)

    # Unit-weight model counts give exact support sizes at every node because
    # the input circuit is deterministic and decomposable.
    counts = {}
    for node in order:
        if isinstance(node, Lit):
            counts[id(node)] = 1
        elif isinstance(node, And):
            counts[id(node)] = counts[id(node.l)] * counts[id(node.r)]
        else:
            counts[id(node)] = counts[id(node.l)] + counts[id(node.r)]

    preprocess_time = time.perf_counter() - t0
    z1, z2 = m1[id(root)], m2[id(root)]
    if z1 <= 0.0 or z2 <= 0.0:
        raise ValueError("both weighted model counts must be positive")

    def iter_models(node):
        """Yield (mask, unnormalised w1-weight, unnormalised w2-weight)."""
        if isinstance(node, Lit):
            yield (
                (1 << node.var) if node.sign else 0,
                float(w1[(node.var, node.sign)]),
                float(w2[(node.var, node.sign)]),
            )
            return

        if not isinstance(node, And):
            yield from iter_models(node.l)
            yield from iter_models(node.r)
            return

        # Materialise only the smaller side.  The larger side is streamed once,
        # which is crucial for OBDD-like circuits where one child is a literal.
        if counts[id(node.l)] <= counts[id(node.r)]:
            small = tuple(iter_models(node.l))
            for rm, rp, rq in iter_models(node.r):
                for lm, lp, lq in small:
                    yield lm | rm, lp * rp, lq * rq
        else:
            small = tuple(iter_models(node.r))
            for lm, lp, lq in iter_models(node.l):
                for rm, rp, rq in small:
                    yield lm | rm, lp * rp, lq * rq

    t0 = time.perf_counter()
    total = 0.0
    correction = 0.0
    support_size = 0
    for _, p, q in iter_models(root):
        support_size += 1
        total, correction = compensated_add(
            total, correction, abs(p / z1 - q / z2)
        )
    enumeration_time = time.perf_counter() - t0

    if support_size != counts[id(root)]:
        raise AssertionError(
            f"support enumeration produced {support_size} models, "
            f"expected {counts[id(root)]}"
        )

    return {
        "bf_mode": "support",
        "d": 0.5 * (total + correction),
        "support_size": support_size,
        "bf_preprocess_time_sec": preprocess_time,
        "bf_enumeration_time_sec": enumeration_time,
        "bf_total_time_sec": preprocess_time + enumeration_time,
    }

def _option_weight(weights, variables, chosen):
    out = 1.0
    for var in variables:
        out *= float(weights[(var, 1 if var == chosen else 0)])
    return out


def brute_force_semantic(path: str):
    """Enumerate the natural combinatorial objects encoded by the CNF."""
    root, w1, w2, _, meta = load_instance(path)
    order = topo_order(root)

    t0 = time.perf_counter()
    m1 = wmc_float(order, w1)
    m2 = wmc_float(order, w2)
    preprocess_time = time.perf_counter() - t0
    z1, z2 = m1[id(root)], m2[id(root)]
    if z1 <= 0.0 or z2 <= 0.0:
        raise ValueError("both weighted model counts must be positive")

    family = meta.get("kind")
    total = 0.0
    correction = 0.0
    support_size = 0
    t0 = time.perf_counter()

    if family in {"3-colouring-path", "3-colouring-cycle"}:
        vertices = int(meta["vertices"])
        option_w1 = []
        option_w2 = []
        for v in range(vertices):
            variables = [3 * v + c for c in range(3)]
            option_w1.append([
                _option_weight(w1, variables, 3 * v + c)
                for c in range(3)
            ])
            option_w2.append([
                _option_weight(w2, variables, 3 * v + c)
                for c in range(3)
            ])

        edges = [(i, i + 1) for i in range(vertices - 1)]
        if family == "3-colouring-cycle":
            edges.append((vertices - 1, 0))

        earlier_neighbours = [[] for _ in range(vertices)]
        for u, v in edges:
            if u < v:
                earlier_neighbours[v].append(u)
            else:
                earlier_neighbours[u].append(v)

        colours = [-1] * vertices

        def visit_vertex(v, p_weight, q_weight):
            nonlocal total, correction, support_size
            if v == vertices:
                support_size += 1
                total, correction = compensated_add(
                    total, correction,
                    abs(p_weight / z1 - q_weight / z2),
                )
                return
            forbidden = {colours[u] for u in earlier_neighbours[v]}
            for colour in range(3):
                if colour in forbidden:
                    continue
                colours[v] = colour
                visit_vertex(
                    v + 1,
                    p_weight * option_w1[v][colour],
                    q_weight * option_w2[v][colour],
                )
            colours[v] = -1

        visit_vertex(0, 1.0, 1.0)

    else:
        raise ValueError(
            f"semantic BF does not support benchmark family {family!r}; "
            "use --mode support"
        )

    enumeration_time = time.perf_counter() - t0
    return {
        "bf_mode": "semantic",
        "d": 0.5 * (total + correction),
        "support_size": support_size,
        "bf_preprocess_time_sec": preprocess_time,
        "bf_enumeration_time_sec": enumeration_time,
        "bf_total_time_sec": preprocess_time + enumeration_time,
    }




def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("instance")
    parser.add_argument("--mode", choices=("semantic", "support"), default="semantic")
    args = parser.parse_args()
    runner = {
        "semantic": brute_force_semantic,
        "support": brute_force_support,
    }[args.mode]
    csv.writer(sys.stdout, lineterminator="\n").writerows(runner(args.instance).items())


if __name__ == "__main__":
    main()
