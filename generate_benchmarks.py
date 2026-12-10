"""Generate configurable CNFgen benchmarks and compile them to d-DNNF.

Examples
--------
Path and cycle 3-colouring with 3,...,10 vertices and five weight pairs::

    python generate_benchmarks.py --families coloring-path,coloring-cycle \
        --coloring-vertices 3-10 --weights-per-formula 5 \
        --outdir instances --force
"""
from __future__ import annotations

import argparse
import csv
import random
import shutil
from fractions import Fraction
from pathlib import Path
from typing import Iterable, Sequence

import cnfgen

from circuit import (
    compile_cnf_d4,
    load_d4,
    save_weights,
    topo_order,
    write_dimacs,
)

Clause = tuple[int, ...]


# ---------------------------------------------------------------------------
# CLI parsing


def parse_int_set(text: str) -> list[int]:
    """Parse comma-separated integers and inclusive ranges, e.g. ``2,4-6``."""
    values: set[int] = set()
    for raw_piece in text.split(","):
        piece = raw_piece.strip()
        if not piece:
            continue
        separator = "-" if "-" in piece else (":" if ":" in piece else None)
        if separator is None:
            values.add(int(piece))
            continue
        left, right = piece.split(separator, 1)
        start, stop = int(left), int(right)
        if start > stop:
            raise argparse.ArgumentTypeError(
                f"invalid decreasing range '{piece}'"
            )
        values.update(range(start, stop + 1))
    if not values:
        raise argparse.ArgumentTypeError("expected at least one integer")
    return sorted(values)


def parse_families(text: str) -> list[str]:
    aliases = {
        "coloring-path": "3-colouring-path",
        "3-colouring-path": "3-colouring-path",
        "coloring-cycle": "3-colouring-cycle",
        "3-colouring-cycle": "3-colouring-cycle",
    }
    out = []
    for item in text.split(","):
        key = item.strip().lower()
        if key not in aliases:
            raise argparse.ArgumentTypeError(
                f"unknown family '{item}'; choose coloring-path or coloring-cycle"
            )
        canonical = aliases[key]
        if canonical not in out:
            out.append(canonical)
    return out


# ---------------------------------------------------------------------------
# CNFgen formula families


def path_edges(n: int) -> list[tuple[int, int]]:
    return [(i, i + 1) for i in range(1, n)]


def cycle_edges(n: int) -> list[tuple[int, int]]:
    return path_edges(n) + [(n, 1)]


def cnfgen_graph(n_vertices: int, edges: Iterable[tuple[int, int]], name: str):
    graph = cnfgen.Graph(n_vertices, name=name)
    graph.add_edges_from(edges)
    return graph


def formula_to_clauses(formula) -> tuple[int, list[Clause]]:
    return formula.number_of_variables(), [tuple(c) for c in formula.clauses()]


def build_base_formulas(
    families: Sequence[str],
    coloring_vertices: Sequence[int],
):
    specs = []

    for family, edge_builder in (
        ("3-colouring-path", path_edges),
        ("3-colouring-cycle", cycle_edges),
    ):
        if family not in families:
            continue
        for n_vertices in coloring_vertices:
            if n_vertices < 2 or (family == "3-colouring-cycle" and n_vertices < 3):
                continue
            graph = cnfgen_graph(
                n_vertices,
                edge_builder(n_vertices),
                f"{family}-{n_vertices}",
            )
            formula = cnfgen.GraphColoringFormula(graph, 3, functional=True)
            n_vars, clauses = formula_to_clauses(formula)
            specs.append({
                "family": family,
                "params": f"vertices={n_vertices}",
                "scale": [n_vertices],
                "n_vars": n_vars,
                "clauses": clauses,
                "vertices": n_vertices,
            })

    return specs


# ---------------------------------------------------------------------------
# Literal weights


def random_weights(
    n_vars: int,
    rng: random.Random,
    min_percent: int,
    max_percent: int,
):
    if not (1 <= min_percent <= max_percent <= 99):
        raise ValueError("weight percentages must satisfy 1 <= min <= max <= 99")
    weights = {}
    for x in range(n_vars):
        p = Fraction(rng.randint(min_percent, max_percent), 100)
        weights[(x, 1)] = p
        weights[(x, 0)] = 1 - p
    return weights


def perturb_all(weights, n_vars: int, rng: random.Random, epsilon: Fraction):
    perturbed = dict(weights)
    lower = Fraction(1, 10**9)
    upper = 1 - lower
    for x in range(n_vars):
        direction = rng.choice((-1, 1))
        p = weights[(x, 1)] + direction * epsilon
        if not (lower <= p <= upper):
            p = weights[(x, 1)] - direction * epsilon
        if not (lower <= p <= upper):
            raise ValueError("perturbation leaves the positive-weight range")
        perturbed[(x, 1)] = p
        perturbed[(x, 0)] = 1 - p
    return perturbed


# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outdir", default="instances")
    parser.add_argument("--families", type=parse_families,
                        default=parse_families("coloring-path,coloring-cycle"))
    parser.add_argument("--coloring-vertices", type=parse_int_set,
                        default=parse_int_set("20-29"))
    parser.add_argument("--weights-per-formula", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weight-min-percent", type=int, default=5)
    parser.add_argument("--weight-max-percent", type=int, default=95)
    parser.add_argument("--perturb-eps", default="1/100000000")
    parser.add_argument("--max-nodes", type=int, default=0,
                        help="discard compiled circuits above this size; 0 disables")
    parser.add_argument("--d4", default="d4",
                        help="path to the d4 executable (default: d4 on PATH)")
    parser.add_argument("--compile-timeout", type=float, default=None,
                        help="optional d4 timeout per base formula")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.weights_per_formula < 1:
        raise SystemExit("--weights-per-formula must be positive")

    outdir = Path(args.outdir)
    if outdir.exists():
        if not args.force:
            raise SystemExit(f"'{outdir}' exists; pass --force to regenerate it")
        shutil.rmtree(outdir)
    outdir.mkdir(parents=True)

    perturb_eps = Fraction(args.perturb_eps)
    specs = build_base_formulas(
        args.families,
        args.coloring_vertices,
    )
    if not specs:
        raise SystemExit("the selected parameters produced no base formulas")

    manifest = []
    instance_index = 0
    topology_id = 0

    for spec in specs:
        cnf_name = f"formula_{topology_id:04d}.cnf"
        nnf_name = f"formula_{topology_id:04d}.nnf"
        cnf_path, nnf_path = outdir / cnf_name, outdir / nnf_name
        write_dimacs(cnf_path, spec["n_vars"], spec["clauses"])
        compile_cnf_d4(
            cnf_path,
            nnf_path,
            d4=args.d4,
            timeout=args.compile_timeout,
        )
        root = load_d4(nnf_path, spec["n_vars"])
        if root is None:
            raise RuntimeError(f"d4 compiled satisfiable benchmark {cnf_name} to false")
        n_nodes = len(topo_order(root))
        if args.max_nodes and n_nodes > args.max_nodes:
            cnf_path.unlink()
            nnf_path.unlink()
            continue

        for weight_index in range(args.weights_per_formula):
            rng = random.Random(args.seed + 10000 * topology_id + weight_index)
            w1 = random_weights(
                spec["n_vars"], rng,
                args.weight_min_percent, args.weight_max_percent,
            )
            w2 = perturb_all(w1, spec["n_vars"], rng, perturb_eps)
            name = f"inst_{instance_index:04d}.csv"
            meta = {
                "instance": name,
                "circuit": nnf_name,
                "cnf": cnf_name,
                "kind": spec["family"],
                "params": spec["params"],
                "scale": "|".join(map(str, spec["scale"])),
                "n_vars": spec["n_vars"],
                "n_nodes": n_nodes,
                "cnf_clauses": len(spec["clauses"]),
                "weights": f"all-variable perturbation {perturb_eps}",
                "topology_id": topology_id,
                "weight_seed": weight_index,
                "weight_index": weight_index,
                **{k: v for k, v in spec.items()
                   if k not in {"family", "params", "scale", "n_vars", "clauses"}},
            }
            save_weights(outdir / name, w1, w2, spec["n_vars"])
            manifest.append(meta)
            instance_index += 1

        print(
            f"{spec['family']:<24} {spec['params']:<28} "
            f"vars={spec['n_vars']:>3} nodes={n_nodes:>6} "
            f"weights={args.weights_per_formula}",
            flush=True,
        )
        topology_id += 1

    if not manifest:
        raise SystemExit("no instances survived the selected constraints")
    fields = [
        "instance", "circuit", "cnf", "kind", "params", "scale", "n_vars",
        "n_nodes", "cnf_clauses", "weights", "topology_id", "weight_seed",
        "weight_index", "vertices",
    ]
    with open(outdir / "manifest.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(manifest)

    print(
        f"wrote {len(manifest)} instances from {topology_id} base formulas "
        f"to '{outdir}'"
    )


if __name__ == "__main__":
    main()
