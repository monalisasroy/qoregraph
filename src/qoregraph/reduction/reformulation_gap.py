"""The reformulation gap: how much the penalty-versus-profit choice
changes the reported result, measured.

reformulate.py's own docstring states the risk plainly: the penalty
route's approximation ratio can be inflated, because an infeasible
bitstring that violates a cheap edge can still outscore a feasible one
under a heuristic solver that has not reached the true optimum, while
the profit route carries no such penalty term to inflate against, at
the cost of needing repair more often (reformulate.py's own star-plus-
isolated-edge case is the exact degeneracy this trades in). Which route wins is
an open question, so this module runs the actual comparison instead of asserting
an answer either route's derivation alone would suggest.

The comparison anneals both QUBOs on the same kernel, same sweep
budget, same seed, so the only thing allowed to differ is which
objective the walk is climbing. Each route's raw annealed bitstring is
decoded to an independent-set candidate (route-specific: identity for
penalty, the vertex complement for profit) and scored 2 ways: whether
that raw decode was already a feasible independent set with no repair
at all (the number reformulate.py's docstring warns about), and
its weight after repair.py's feasibility-and-maximality pass, which is
the number reported anywhere else in this package and so the
only one directly comparable between routes. Both are divided by the
kernel's true optimum (HiGHS, exact regardless of size) to give an
approximation ratio, and the reported gap is profit's ratio minus
penalty's, so a positive gap means profit reached more of the optimum
under this solver and budget, on this instance, not in general.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx

from qoregraph.solvers.anneal import anneal_qubo
from qoregraph.solvers.baselines import highs_max_independent_set
from qoregraph.graphs import is_independent_set, total_node_weight
from qoregraph.reduction.reformulate import PROFIT_COVER_WEIGHTED_ROUTE, ROUTES, reformulate
from qoregraph.reduction.repair import repair_to_independent_set


@dataclass(frozen=True)
class RouteOutcome:
    """1 route's outcome on 1 kernel: whether the raw annealed decode was
    already feasible, its weight after repair, and that weight's
    approximation ratio against the kernel's true optimum."""

    route: str
    raw_feasible: bool
    repaired_weight: float
    approximation_ratio: float


@dataclass(frozen=True)
class ReformulationGapResult:
    """Both routes' outcomes on 1 kernel, and the gap between them."""

    label: str
    n_after_reduction: int
    optimum_weight: float
    penalty: RouteOutcome
    profit: RouteOutcome

    @property
    def gap(self) -> float:
        """profit's approximation ratio minus penalty's; positive means
        profit reached more of the optimum under this comparison."""
        return self.profit.approximation_ratio - self.penalty.approximation_ratio


def _route_outcome(graph: nx.Graph, route: str, optimum_weight: float, sweeps: int, seed: int) -> RouteOutcome:
    qubo = reformulate(graph, route)
    annealed = anneal_qubo(qubo, start=None, sweeps=sweeps, seed=seed)
    decoded = qubo.decode_independent_set(annealed.chosen)
    raw_feasible = is_independent_set(graph, decoded)
    repaired = repair_to_independent_set(graph, decoded)
    repaired_weight = total_node_weight(graph, repaired)
    ratio = 1.0 if optimum_weight == 0 else repaired_weight / optimum_weight
    return RouteOutcome(
        route=route, raw_feasible=raw_feasible, repaired_weight=repaired_weight, approximation_ratio=ratio
    )


def compare_reformulations(graph: nx.Graph, label: str, sweeps: int = 300, seed: int = 1) -> ReformulationGapResult:
    """Anneal both reformulation routes on graph under an identical
    budget and report the gap between the approximation ratios each
    reaches, after repair.

    graph is the kernel the comparison runs on, the same object
    precondition.py and patch.py act on, not the original instance;
    a caller wanting the gap on a full instance passes reduce.py's own
    kernel through first. The true optimum is computed once, by HiGHS
    (exact for any size this package can build a QUBO for), and shared
    by both ratios so they are directly comparable.
    """
    optimum_weight = total_node_weight(graph, highs_max_independent_set(graph))
    penalty = _route_outcome(graph, "penalty", optimum_weight, sweeps, seed)
    profit = _route_outcome(graph, PROFIT_COVER_WEIGHTED_ROUTE, optimum_weight, sweeps, seed)
    return ReformulationGapResult(
        label=label, n_after_reduction=graph.number_of_nodes(), optimum_weight=optimum_weight, penalty=penalty, profit=profit
    )


__all__ = ["ROUTES", "ReformulationGapResult", "RouteOutcome", "compare_reformulations"]
