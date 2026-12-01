"""The multiplicative penalty rule FAIRNESS.md control 3 specifies:
penalty = c * max_i(w_i), c swept over a study grid, identical across
every arm and every backend, recorded on every row.

Not a qoregraph.reduction.reformulate.penalty_qubo edit. That function's
own fixed additive rule, lambda = max_i(w_i) + 1, is a different,
also-valid choice (sufficient for correctness, proved in its own
docstring) and is the package's tested default; this module is the
swept alternative FAIRNESS.md names as a control, built the same way
warm_start_qaoa_solver.py and dominance_reduction.py were: a standalone
function reusing the package's own QUBO shape, not a change to it.

Why this matters enough to be its own module rather than an inline
kwarg: an annealing-schedule experiment showed one
solver, on one patch, move from catastrophic failure to the
exact certified optimum and back to failure as one scale-sensitive
parameter crossed the instance's own energy scale. Penalty multiplier
is the analogous knob one stage earlier in the pipeline, and
FAIRNESS.md's own text calls it out directly: "Handing both [QAOA and
DCQO] the same unnormalised MWIS Hamiltonian therefore hands QAOA a
scale-free problem and DCQO a scale-dependent one," and the penalty
multiplier is part of what sets that scale before renormalisation ever
enters.
"""

from __future__ import annotations

import pathlib
import sys

_REPO_SRC = pathlib.Path(__file__).resolve().parents[1]  # src/tools/ -> src/
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

import networkx as nx

from qoregraph.graphs import node_weight
from qoregraph.reduction.reformulate import PENALTY_ROUTE, QUBO
from qoregraph.reduction.reformulate import validate_nonnegative_weights, validate_simple_undirected


def penalty_qubo_with_multiplier(graph: nx.Graph, multiplier: float = 1.1) -> QUBO:
    """penalty = multiplier * max_i(w_i). multiplier must exceed 1.0 for
    the same correctness argument penalty_qubo's own docstring gives
    (lambda must exceed every weight, not merely equal the largest one);
    this function does not re-derive that proof, it re-applies it with a
    different lambda.
    """
    validate_simple_undirected(graph)
    validate_nonnegative_weights(graph)
    vertices = frozenset(graph.nodes)
    weights = {v: node_weight(graph, v) for v in vertices}
    max_weight = max(weights.values()) if weights else 0.0
    if multiplier <= 1.0 and max_weight > 0:
        raise ValueError(
            f"multiplier={multiplier} does not exceed 1.0; FAIRNESS.md's own valid range is "
            f"'every value above max_i w_i', i.e. multiplier > 1.0 here, not >= 1.0"
        )
    penalty = multiplier * max_weight
    linear = dict(weights)
    quadratic = {frozenset((u, v)): -penalty for u, v in graph.edges}
    return QUBO(vertices=vertices, linear=linear, quadratic=quadratic, route=PENALTY_ROUTE)


__all__ = ["penalty_qubo_with_multiplier"]
