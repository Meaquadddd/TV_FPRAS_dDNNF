"""d-DNNF circuits, a d4 adapter, and CSV benchmark-instance loading.

Circuits are rooted DAGs with three node types:
  Lit(var, sign)  -- leaf labelled by a literal (sign=1 positive, sign=0 negative)
  And(l, r)       -- decomposable conjunction (disjoint child scopes; asserted)
  Or(l, r)        -- smooth disjunction (equal child scopes; asserted)

Decomposability is asserted by ``And`` and smoothness by ``Or``.  Determinism is
assumed: it holds because d4 produces decision-DNNF.

Weight functions are dictionaries mapping ``(variable, bit)`` to a positive
number.  Benchmark circuits stay in d4's native ``.nnf`` format; per-instance
weights and the corpus manifest use CSV.
"""
from __future__ import annotations

import csv
from fractions import Fraction
import math
import os
from pathlib import Path
import subprocess


class Lit:
    def __init__(self, var, sign):
        self.var, self.sign = var, sign
        self.scope = frozenset([var])

    def sat(self, tau):
        return tau[self.var] == self.sign


class And:
    def __init__(self, l, r):
        assert not (l.scope & r.scope), "AND node is not decomposable"
        self.l, self.r = l, r
        self.scope = l.scope | r.scope

    def sat(self, tau):
        return self.l.sat(tau) and self.r.sat(tau)


class Or:
    def __init__(self, l, r):
        assert l.scope == r.scope, "OR node is not smooth"
        self.l, self.r = l, r
        self.scope = l.scope

    def sat(self, tau):
        return self.l.sat(tau) or self.r.sat(tau)


# ---------------------------------------------------------------- traversal

def topo_order(root):
    """All nodes, children before parents, each once (DAG-safe)."""
    seen, order = set(), []

    def go(v):
        key = id(v)
        if key in seen:
            return
        seen.add(key)
        if isinstance(v, (And, Or)):
            go(v.l)
            go(v.r)
        order.append(v)

    go(root)
    return order


# ---------------------------------------------------------------- d4 adapter

_TRUE = object()
_FALSE = object()


def _scope(node):
    return frozenset() if node in (_TRUE, _FALSE) else node.scope


def _and_all(nodes):
    nodes = [node for node in nodes if node is not _TRUE]
    if any(node is _FALSE for node in nodes):
        return _FALSE
    if not nodes:
        return _TRUE
    while len(nodes) > 1:
        nxt = []
        it = iter(nodes)
        for left in it:
            right = next(it, None)
            nxt.append(left if right is None else And(left, right))
        nodes = nxt
    return nodes[0]


def _or_all(nodes):
    nodes = [node for node in nodes if node is not _FALSE]
    if not nodes:
        return _FALSE
    if any(node is _TRUE for node in nodes):
        if len(nodes) != 1:
            raise ValueError("d4 produced a nondeterministic OR containing true")
        return _TRUE
    while len(nodes) > 1:
        nxt = []
        it = iter(nodes)
        for left in it:
            right = next(it, None)
            nxt.append(left if right is None else Or(left, right))
        nodes = nxt
    return nodes[0]


def load_d4(path, n_vars):
    """Read d4's edge-literal format and return a smooth binary d-DNNF.

    d4 numbers variables from 1; ``Lit`` numbers them from 0.  Propagated
    literals stored on d4 arcs are expanded into decomposable AND nodes, and
    OR children are smoothed before being passed to the rest of the code.
    """
    kinds = {}
    arcs = {}
    targets = set()
    first_node_id = None

    with open(path, encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            line = raw.strip()
            if not line or line.startswith("c"):
                continue
            fields = line.split()
            if fields[-1] != "0":
                raise ValueError(f"{path}:{line_number}: line must end in 0")

            if fields[0] in {"o", "a", "t", "f"}:
                if len(fields) != 3:
                    raise ValueError(f"{path}:{line_number}: malformed node")
                node_id = int(fields[1])
                if node_id in kinds:
                    raise ValueError(f"{path}:{line_number}: duplicate node {node_id}")
                if first_node_id is None:
                    first_node_id = node_id
                kinds[node_id] = fields[0]
                continue

            if len(fields) < 3:
                raise ValueError(f"{path}:{line_number}: malformed arc")
            source, target = int(fields[0]), int(fields[1])
            literals = tuple(int(value) for value in fields[2:-1])
            if any(lit == 0 or abs(lit) > n_vars for lit in literals):
                raise ValueError(f"{path}:{line_number}: literal outside 1..{n_vars}")
            arcs.setdefault(source, []).append((target, literals))
            targets.add(target)

    if not kinds:
        raise ValueError(f"{path}: no d4 nodes found")
    expected_ids = set(range(1, len(kinds) + 1))
    if set(kinds) != expected_ids:
        raise ValueError(f"{path}: d4 node ids must be consecutive from 1")
    if first_node_id != 1:
        raise ValueError(f"{path}: d4 root node 1 must be declared first")
    referenced = set(arcs) | targets
    missing = referenced - set(kinds)
    if missing:
        raise ValueError(f"{path}: arcs reference undeclared nodes {sorted(missing)}")
    roots = set(kinds) - targets
    if len(roots) != 1:
        raise ValueError(f"{path}: expected one root, found {sorted(roots)}")
    root_id = next(iter(roots))
    if root_id != 1:
        raise ValueError(f"{path}: d4 root must be node 1, found {root_id}")

    tautologies = {}

    def tautology(variables):
        variables = tuple(sorted(variables))
        if not variables:
            return _TRUE
        if variables not in tautologies:
            tautologies[variables] = _and_all(
                Or(Lit(var, 1), Lit(var, 0)) for var in variables
            )
        return tautologies[variables]

    def smooth_to(node, variables):
        variables = frozenset(variables)
        if node is _FALSE:
            return _FALSE
        missing_vars = variables - _scope(node)
        return _and_all((node, tautology(missing_vars)))

    memo = {}
    active = set()

    def build(node_id):
        if node_id in memo:
            return memo[node_id]
        if node_id in active:
            raise ValueError(f"{path}: cycle involving node {node_id}")
        active.add(node_id)
        kind = kinds[node_id]

        if kind == "t":
            node = _TRUE
        elif kind == "f":
            node = _FALSE
        else:
            terms = []
            for child_id, edge_literals in arcs.get(node_id, ()):
                by_var = {}
                for literal in edge_literals:
                    var, sign = abs(literal) - 1, int(literal > 0)
                    if var in by_var:
                        raise ValueError(
                            f"{path}: edge {node_id}->{child_id} propagates "
                            f"variable {var + 1} more than once"
                        )
                    by_var[var] = sign
                child = build(child_id)
                literals = [Lit(var, sign) for var, sign in sorted(by_var.items())]
                try:
                    terms.append(_and_all((*literals, child)))
                except AssertionError as exc:
                    raise ValueError(
                        f"{path}: edge {node_id}->{child_id} is not decomposable"
                    ) from exc

            if kind == "a":
                node = _and_all(terms)
            else:
                live_terms = [term for term in terms if term is not _FALSE]
                union_scope = frozenset().union(*map(_scope, live_terms)) if live_terms else frozenset()
                node = _or_all(smooth_to(term, union_scope) for term in live_terms)

        active.remove(node_id)
        memo[node_id] = node
        return node

    root = build(root_id)
    orphans = set(kinds) - set(memo)
    if orphans:
        raise ValueError(f"{path}: nodes not reachable from root: {sorted(orphans)}")
    if root is _FALSE:
        return None
    root = smooth_to(root, range(n_vars))
    if root is _TRUE:
        raise ValueError("cannot represent a zero-variable true circuit")
    return root


def write_dimacs(path, n_vars, clauses):
    """Write integer clauses in DIMACS CNF format."""
    clause_list = [tuple(int(lit) for lit in clause) for clause in clauses]
    with open(path, "w", encoding="ascii") as handle:
        handle.write(f"p cnf {n_vars} {len(clause_list)}\n")
        for clause in clause_list:
            if any(lit == 0 or abs(lit) > n_vars for lit in clause):
                raise ValueError(f"CNF literal outside 1..{n_vars}: {clause}")
            handle.write(" ".join(map(str, clause)) + " 0\n")


def compile_cnf_d4(cnf_path, nnf_path, d4="d4", timeout=None):
    """Run d4 on a DIMACS file and leave its native output at ``nnf_path``."""
    executable = os.fspath(d4)
    cnf_path, nnf_path = Path(cnf_path), Path(nnf_path)
    nnf_path.unlink(missing_ok=True)
    try:
        completed = subprocess.run(
            [executable, "-dDNNF", os.fspath(cnf_path), f"-out={nnf_path}"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"d4 executable not found: {executable!r}; install d4 or pass --d4"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"d4 compilation timed out after {timeout}s") from exc

    if completed.returncode != 0 or not nnf_path.is_file():
        detail = (completed.stderr or completed.stdout).strip()
        raise RuntimeError(
            f"d4 compilation failed with exit code {completed.returncode}"
            + (f": {detail}" if detail else "")
        )
    return nnf_path


# ---------------------------------------------------------------- inference

def wmc_float(order, weights):
    """Weighted model counts for every node in ``order``; all must be positive."""
    table = {}
    for node in order:
        if isinstance(node, Lit):
            value = float(weights[(node.var, node.sign)])
        elif isinstance(node, And):
            value = table[id(node.l)] * table[id(node.r)]
        else:
            value = table[id(node.l)] + table[id(node.r)]
        if not value > 0.0 or not math.isfinite(value):
            raise FloatingPointError(
                f"nonpositive or nonfinite weighted model count {value!r}; "
                "the input weights must be strictly positive and the instance "
                "small enough to avoid float64 underflow"
            )
        table[id(node)] = value
    return table


# ---------------------------------------------------------------- CSV instances

def _number_to_str(value):
    if isinstance(value, Fraction):
        return f"{value.numerator}/{value.denominator}"
    return repr(float(value))


def save_weights(path, w1, w2, n_vars):
    """Write one row per variable, preserving exact rational spellings."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("variable", "w1_false", "w1_true", "w2_false", "w2_true"))
        for var in range(n_vars):
            writer.writerow((
                var + 1,
                _number_to_str(w1[(var, 0)]),
                _number_to_str(w1[(var, 1)]),
                _number_to_str(w2[(var, 0)]),
                _number_to_str(w2[(var, 1)]),
            ))


def load_weights(path):
    """Return ``(w1, w2, n_vars)`` from a generator weight CSV."""
    w1, w2 = {}, {}
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for expected, row in enumerate(rows, 1):
        variable = int(row["variable"])
        if variable != expected:
            raise ValueError(f"{path}: expected variable {expected}, got {variable}")
        var = variable - 1
        w1[(var, 0)] = float(Fraction(row["w1_false"]))
        w1[(var, 1)] = float(Fraction(row["w1_true"]))
        w2[(var, 0)] = float(Fraction(row["w2_false"]))
        w2[(var, 1)] = float(Fraction(row["w2_true"]))
    if not rows:
        raise ValueError(f"{path}: weight table is empty")
    return w1, w2, len(rows)


def read_manifest(directory):
    """Read and lightly type a generated ``manifest.csv``."""
    manifest_path = Path(directory) / "manifest.csv"
    with open(manifest_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    integer_fields = {
        "n_vars", "n_nodes", "cnf_clauses", "topology_id", "weight_seed",
        "weight_index", "vertices",
    }
    for row in rows:
        for field in integer_fields:
            if row.get(field) not in (None, ""):
                row[field] = int(row[field])
        row["scale"] = [int(value) for value in row.get("scale", "").split("|") if value]
    return rows


def load_instance(path):
    """Load an instance CSV and its d4 circuit via the sibling manifest."""
    path = Path(path).resolve()
    matches = [row for row in read_manifest(path.parent) if row["instance"] == path.name]
    if len(matches) != 1:
        raise ValueError(f"{path}: expected one matching row in manifest.csv")
    meta = matches[0]
    w1, w2, n_vars = load_weights(path)
    if meta["n_vars"] != n_vars:
        raise ValueError(
            f"{path}: manifest says {meta['n_vars']} variables, weights contain {n_vars}"
        )
    root = load_d4(path.parent / meta["circuit"], n_vars)
    if root is None:
        raise ValueError(f"{meta['circuit']}: circuit is unsatisfiable")
    return root, w1, w2, n_vars, meta
