"""The exact reference engine: exhaustive search over small instances.

Every reduction rule and every reformulation route is cross-checked
against this module before either is trusted, because a brute-force
search over every vertex subset carries no approximation and no
reduction logic of its own to share a defect with the code it checks.
The search itself is bitmask arithmetic over vertex indices, independent
of the networkx traversal the rest of the package uses, so a defect in
one representation is unlikely to reproduce in the other.

The maximum independent set, the maximum clique, the minimum vertex
cover, the maximum cut, and budgeted maximum coverage are each found by
a direct search over subsets feasible for that problem; the clique
search does not route through the graph complement, so the identity
MAXCL(G) = MWIS(complement(G)) the production pipeline relies on is
something this module tests. Every engine this package solves gets 1
of these: a solver built from a different algorithm (a MILP, a QUBO
sample, a circuit) is trusted only once its answer is checked against
this module's answer on instances small enough for both to run, the
principle this file states once rather than leaving each engine to
re-derive its own verification story.

A guard bounds n before the search starts: 2 raised to the 23rd power
subsets is already eight million, and the search is quadratic in n on
top of that, so MAX_EXACT_N stops a call before it hangs a process
rather than after.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx

from qoregraph.graphs import DEFAULT_WEIGHT, coverage_value, cut_value, node_weight

MAX_EXACT_N = 22


@dataclass(frozen=True)
class ExactResult:
    """One exhaustive-search outcome: the vertex subset and its weight.

    vertices is a frozenset in the graph's own vertex labels, already
    translated back from the internal bitmask index.
    """

    vertices: frozenset
    value: float


def _guard_n(n: int) -> None:
    if n > MAX_EXACT_N:
        raise ValueError(
            f"exact search needs 2^n subsets; n={n} exceeds MAX_EXACT_N={MAX_EXACT_N}. "
            "use a baseline (baselines.py) for larger instances."
        )


def _index_graph(graph: nx.Graph) -> tuple[list, list[int], list[float]]:
    """Vertex list, adjacency bitmasks, and node weights, in one fixed order."""
    nodes = list(graph.nodes)
    position = {v: i for i, v in enumerate(nodes)}
    adjacency = [0] * len(nodes)
    for u, v in graph.edges:
        adjacency[position[u]] |= 1 << position[v]
        adjacency[position[v]] |= 1 << position[u]
    weights = [node_weight(graph, v) for v in nodes]
    return nodes, adjacency, weights


def _bits(mask: int):
    """Yield the set bit positions of mask, low to high."""
    x = mask
    while x:
        lsb = x & (-x)
        yield lsb.bit_length() - 1
        x ^= lsb


def _is_independent(subset: int, adjacency: list[int]) -> bool:
    for i in _bits(subset):
        if adjacency[i] & subset:
            return False
    return True


def _is_clique(subset: int, adjacency: list[int]) -> bool:
    for i in _bits(subset):
        others = subset & ~(1 << i)
        if others & ~adjacency[i]:
            return False
    return True


def _is_vertex_cover(subset: int, adjacency: list[int], full_mask: int) -> bool:
    # A vertex cover is exactly the complement of an independent set.
    return _is_independent(full_mask & ~subset, adjacency)


def _search(
    n: int,
    adjacency: list[int],
    weights: list[float],
    feasible,
    maximize: bool,
) -> tuple[int, float]:
    """Exhaustive search over all 2^n subsets for the feasible optimum.

    feasible takes exactly (subset, adjacency) and returns a bool.
    Returns the winning bitmask and its total weight. maximize selects
    whether the best feasible weight is the largest or the smallest;
    the empty set is always feasible for every predicate this module
    uses, so a return value always exists.
    """
    best_mask = 0
    best_value = 0.0 if maximize else float("inf")
    for subset in range(1 << n):
        if not feasible(subset, adjacency):
            continue
        value = sum(weights[i] for i in _bits(subset))
        if (maximize and value > best_value) or (not maximize and value < best_value):
            best_mask, best_value = subset, value
    return best_mask, best_value


def _to_result(mask: int, value: float, nodes: list) -> ExactResult:
    return ExactResult(vertices=frozenset(nodes[i] for i in _bits(mask)), value=value)


def exact_max_independent_set(graph: nx.Graph) -> ExactResult:
    """The maximum-weight independent set, found by direct exhaustive search.

    Raises
    ------
    ValueError
        If the vertex count exceeds MAX_EXACT_N.
    """
    _guard_n(graph.number_of_nodes())
    nodes, adjacency, weights = _index_graph(graph)
    mask, value = _search(len(nodes), adjacency, weights, _is_independent, maximize=True)
    return _to_result(mask, value, nodes)


def exact_max_clique(graph: nx.Graph) -> ExactResult:
    """The maximum-weight clique, found by direct exhaustive search over graph.

    This does not route through the complement graph, unlike the
    production reformulate stage, precisely so that MAXCL(G) equal to
    MWIS(complement(G)) is a claim this function can be used to test.

    Raises
    ------
    ValueError
        If the vertex count exceeds MAX_EXACT_N.
    """
    _guard_n(graph.number_of_nodes())
    nodes, adjacency, weights = _index_graph(graph)
    mask, value = _search(len(nodes), adjacency, weights, _is_clique, maximize=True)
    return _to_result(mask, value, nodes)


def exact_min_vertex_cover(graph: nx.Graph) -> ExactResult:
    """The minimum-weight vertex cover, found by direct exhaustive search.

    Searched directly over vertex-cover-feasible subsets, rather than
    read off as V minus the independent set, so that the identity
    MVC(G) = total_weight(G) - MWIS(G) is a claim the test suite checks
    between two independently run searches rather than a definition baked in
    here.

    Raises
    ------
    ValueError
        If the vertex count exceeds MAX_EXACT_N.
    """
    n = graph.number_of_nodes()
    _guard_n(n)
    nodes, adjacency, weights = _index_graph(graph)
    full_mask = (1 << n) - 1
    best_mask, best_value = full_mask, sum(weights)  # the whole vertex set is always a cover
    for subset in range(1 << n):
        if not _is_vertex_cover(subset, adjacency, full_mask):
            continue
        value = sum(weights[i] for i in _bits(subset))
        if value < best_value:
            best_mask, best_value = subset, value
    return _to_result(best_mask, best_value, nodes)


def exact_max_cut(graph: nx.Graph) -> tuple[frozenset, float]:
    """The maximum-weight cut, found by exhaustive search over bipartitions.

    Returns (side, value): side is the vertex subset on one shore, value
    is the total edge weight crossing it. Every edge weight defaults to
    DEFAULT_WEIGHT, so an unweighted graph is cut by cardinality.

    Raises
    ------
    ValueError
        If the vertex count exceeds MAX_EXACT_N.
    """
    _guard_n(graph.number_of_nodes())
    nodes = list(graph.nodes)
    n = len(nodes)
    best_side: frozenset = frozenset()
    best_value = -1.0
    for subset in range(1 << n):
        side = frozenset(nodes[i] for i in _bits(subset))
        value = cut_value(graph, side)
        if value > best_value:
            best_side, best_value = side, value
    return best_side, best_value


def exact_max_coverage(graph: nx.Graph, budget: int) -> ExactResult:
    """Budgeted maximum coverage, found by exhaustive search: every
    subset of at most budget vertices, scored by graphs.coverage_value
    (the true semantic value, not coverage.CoverageObjective's own
    penalised evaluate()), the winner returned.

    This is the independent reference solvers/baselines.
    highs_max_coverage (a McCormick-linearised MILP) and qoregraph.
    coverage.coverage_qubo (a penalised QUBO) are both checked against,
    a different algorithm (direct enumeration, no penalty
    term, no linearisation) sharing no code with either, matching this
    module's own stated role for every other engine.

    Raises
    ------
    ValueError
        If the vertex count exceeds MAX_EXACT_N, or budget is not a
        positive integer.
    """
    n = graph.number_of_nodes()
    _guard_n(n)
    if not isinstance(budget, int) or budget < 1:
        raise ValueError(f"budget must be a positive integer, got {budget!r}")
    nodes = list(graph.nodes)
    best_mask = 0
    best_value = 0.0  # the empty set is always feasible, coverage_value 0
    for subset in range(1 << n):
        if subset.bit_count() > budget:
            continue
        chosen = frozenset(nodes[i] for i in _bits(subset))
        value = coverage_value(graph, chosen)
        if value > best_value:
            best_mask, best_value = subset, value
    return _to_result(best_mask, best_value, nodes)


__all__ = [
    "DEFAULT_WEIGHT",
    "ExactResult",
    "MAX_EXACT_N",
    "exact_max_clique",
    "exact_max_coverage",
    "exact_max_cut",
    "exact_max_independent_set",
    "exact_min_vertex_cover",
]
