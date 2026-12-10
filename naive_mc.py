"""Sample assignments from P and evaluate the naive Monte Carlo score."""
from __future__ import annotations

import math
from pathlib import Path
import random
import time


class MCContext:
    """Preprocessed sampler for tau ~ P and its score Z(tau)."""

    def __init__(self, instance: Path):
        from circuit import And, Lit, Or, load_instance, topo_order, wmc_float

        started = time.perf_counter()
        root, w1_raw, w2_raw, _, _ = load_instance(instance)
        w1 = {literal: float(value) for literal, value in w1_raw.items()}
        w2 = {literal: float(value) for literal, value in w2_raw.items()}
        if any(value <= 0.0 for value in (*w1.values(), *w2.values())):
            raise ValueError("MC requires strictly positive literal weights")

        order = topo_order(root)
        m1 = wmc_float(order, w1)
        m2 = wmc_float(order, w2)
        z1 = float(m1[id(root)])
        z2 = float(m2[id(root)])
        if not (z1 > 0.0 and z2 > 0.0):
            raise ValueError("root weighted model counts must be positive")

        self.root = root
        self.Lit = Lit
        self.And = And
        self.Or = Or
        self.variables = tuple(sorted(root.scope))
        self.branch_cdf = {}
        for node in order:
            if isinstance(node, Or):
                left_probability = float(m1[id(node.l)] / m1[id(node)])
                self.branch_cdf[id(node)] = min(1.0, max(0.0, left_probability))

        self.literal_log_ratio = {
            literal: math.log(w2[literal]) - math.log(w1[literal])
            for literal in w1
        }
        self.log_normalizer_ratio = math.log(z1) - math.log(z2)
        self.n_nodes = len(order)
        self.n_or = sum(isinstance(node, Or) for node in order)
        self.preprocess_time = time.perf_counter() - started

    def _sample_assignment(self, node, rng, assignment):
        if isinstance(node, self.Lit):
            assignment[node.var] = node.sign
        elif isinstance(node, self.And):
            self._sample_assignment(node.l, rng, assignment)
            self._sample_assignment(node.r, rng, assignment)
        else:
            child = node.l if rng.random() < self.branch_cdf[id(node)] else node.r
            self._sample_assignment(child, rng, assignment)

    def draw_score(self, rng: random.Random) -> float:
        assignment = {}
        self._sample_assignment(self.root, rng, assignment)
        log_q_over_p = self.log_normalizer_ratio + math.fsum(
            self.literal_log_ratio[(variable, assignment[variable])]
            for variable in self.variables
        )
        if log_q_over_p >= 0.0:
            return 0.0
        return min(1.0, max(0.0, -math.expm1(log_q_over_p)))
