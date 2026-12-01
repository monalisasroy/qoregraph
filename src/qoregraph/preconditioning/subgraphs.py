"""Bounded-size divide and conquer for independent sets.

The outer loop of Guth Jarkovsky et al. (arXiv:2606.11383): select a
subgraph of at most k vertices, solve the independent-set problem on it
with any dispatched backend, repair the subgraph solution to
independence, add it to the global solution, remove its closed
neighbourhood from the working graph, and iterate until the working
graph is empty. At k = 1 with the weight-dense selector this reduces
exactly to the weight-over-degree-plus-1 greedy of Sakai, Togasaki,
and Yamazaki (2003), the reduction the paper itself states, and the
test suite pins that equivalence.

Three selectors are provided, the design space the paper's outlook
names as open. weight-dense takes the k highest weight-over-degree-
plus-1 vertices of the working graph, the analogue of the paper's
most-full-trips criterion in a setting where only the graph and its
weights exist. weight-biased samples k vertices without replacement
with probability proportional to weight, the diversity-preserving
middle ground the paper motivates. edge-sparse grows a patch from the
highest-weight-density seed, at each step adding the vertex that adds
the fewest edges into the patch, breaking ties by weight density, so
the induced subgraph stays gate-cheap on hardware where every edge
costs one two-qubit interaction.

Every selector respects the cap exactly: no returned subgraph exceeds
min(k, the caller's stated budget), so a quantum backend behind the
dispatcher is never handed more vertices than it was budgeted for.
"""

from __future__ import annotations

import random

import networkx as nx

from qoregraph.graphs import node_weight
from qoregraph.reduction.repair import repair_to_independent_set
from qoregraph.solvers.dispatch import solve_independent_set

SELECTORS = ("weight-dense", "weight-biased", "edge-sparse")


def _weight_density(graph: nx.Graph, v) -> float:
    return node_weight(graph, v) / (graph.degree(v) + 1)


def select_weight_dense(graph: nx.Graph, k: int, seed: int = 1) -> set:
    """The k vertices with the highest weight-over-degree-plus-1 ratio.

    Ties are broken by the vertex label's sorted order, so the selection
    is deterministic for a given graph; seed is accepted for a uniform
    selector signature and is unused here.
    """
    del seed
    ranked = sorted(graph.nodes, key=lambda v: (-_weight_density(graph, v), str(v)))
    return set(ranked[:k])


def select_weight_biased(graph: nx.Graph, k: int, seed: int = 1) -> set:
    """k vertices sampled without replacement, probability proportional to weight."""
    rng = random.Random(seed)
    remaining = list(graph.nodes)
    chosen: set = set()
    while remaining and len(chosen) < k:
        weights = [node_weight(graph, v) for v in remaining]
        pick = rng.choices(range(len(remaining)), weights=weights, k=1)[0]
        chosen.add(remaining.pop(pick))
    return chosen


def select_edge_sparse(graph: nx.Graph, k: int, seed: int = 1) -> set:
    """Grow a patch of k vertices adding the fewest induced edges per step.

    The seed vertex is the highest weight-density vertex; each following
    step adds the vertex with the fewest neighbours already inside the
    patch, breaking ties by weight density, so the induced subgraph
    stays edge-light at fixed size. seed is accepted for a uniform
    signature and is unused, since the growth is deterministic.
    """
    del seed
    if graph.number_of_nodes() == 0:
        return set()
    start = max(graph.nodes, key=lambda v: (_weight_density(graph, v), str(v)))
    chosen = {start}
    while len(chosen) < min(k, graph.number_of_nodes()):
        best = None
        best_rank = None
        for v in graph.nodes:
            if v in chosen:
                continue
            edges_in = sum(1 for u in graph.neighbors(v) if u in chosen)
            rank = (edges_in, -_weight_density(graph, v), str(v))
            if best_rank is None or rank < best_rank:
                best, best_rank = v, rank
        chosen.add(best)
    return chosen


_SELECT = {
    "weight-dense": select_weight_dense,
    "weight-biased": select_weight_biased,
    "edge-sparse": select_edge_sparse,
}


def divide_and_conquer(
    graph: nx.Graph,
    backend: str,
    k: int,
    selector: str = "weight-dense",
    seed: int = 1,
    qubit_budget: int | None = None,
    dcqo_backend: str = "statevector",
    engine: str = "numpy",
    dcqo_method: str = "local_y",
    mps_bond_dimension: int = 8,
) -> frozenset:
    """Algorithm 1 of arXiv:2606.11383 over any dispatched backend.

    Select at most k vertices of the working graph by the named
    selector, solve that induced subgraph with the backend through the
    shared dispatcher, repair the subgraph answer to independence
    within the subgraph, add it, remove its closed neighbourhood, and
    iterate until the working graph is empty. The returned set is an
    independent set of the input graph by construction, and the test
    suite asserts it rather than assuming it. k is capped by
    qubit_budget when one is given, so the budget is a checked contract
    here exactly as in the pipeline. dcqo_backend, engine, and
    dcqo_method carry the same meaning and the same per-backend reach
    as in divide_by_community, and for the same reason: this function
    is divide_by_community's own fallback for a community larger than
    qubit_budget, reached through the identical dispatcher call.
    """
    if selector not in _SELECT:
        raise ValueError(f"selector must be one of {SELECTORS}, got {selector!r}")
    if k < 1:
        raise ValueError(f"subgraph size k must be at least 1, got {k}")
    if qubit_budget is not None:
        k = min(k, qubit_budget)

    working = graph.copy()
    solution: set = set()
    round_index = 0
    while working.number_of_nodes() > 0:
        patch = _SELECT[selector](working, k, seed=seed + round_index)
        sub = working.subgraph(patch).copy()
        if backend == "dcqo":
            kwargs = {"dcqo_backend": dcqo_backend, "dcqo_method": dcqo_method, "mps_bond_dimension": mps_bond_dimension}
        elif backend in ("qaoa", "qaoa-layerwise", "adapt-qaoa", "qaoa-mps"):
            kwargs = {"engine": engine}
        else:
            kwargs = {}
        raw = solve_independent_set(sub, backend, seed=seed + round_index, qubit_budget=k, **kwargs)
        accepted = repair_to_independent_set(sub, raw)
        if not accepted:
            # A backend may return an empty set on a pathological patch;
            # taking the best single vertex of the patch keeps the loop
            # advancing and reduces to the greedy step, the paper's own
            # k = 1 behaviour, rather than stalling.
            accepted = {max(patch, key=lambda v: _weight_density(working, v))}
        solution.update(accepted)
        closed = set(accepted)
        for v in accepted:
            closed.update(working.neighbors(v))
        working.remove_nodes_from(closed)
        round_index += 1
    return frozenset(solution)


def divide_by_community(
    graph: nx.Graph,
    backend: str,
    seed: int = 1,
    qubit_budget: int | None = None,
    dcqo_backend: str = "statevector",
    engine: str = "numpy",
    dcqo_method: str = "local_y",
    mps_bond_dimension: int = 8,
) -> frozenset:
    """The community-detection hybrid route: Louvain-partition graph
    (qoregraph.preconditioning.patch.louvain_patches, not reimplemented
    here), solve each community's own induced subgraph independently
    through the shared dispatcher, and repair the union against the
    full graph once.

    This is a different selection principle from the 3
    selectors above, not a 4th entry in SELECTORS/_SELECT: weight-dense,
    weight-biased, and edge-sparse each build 1 bounded-size patch at a
    time and remove it before choosing the next, so no 2 patches ever
    overlap in the way 2 communities are guaranteed not to (Louvain
    communities already partition the vertex set); the difference this
    function's own repair step exists for is that communities are
    solved for independence WITHIN each community, but inter-community
    edges are not seen by any single community's solve, so the union
    can violate independence at a boundary edge and needs 1 final
    repair pass against the whole graph, which divide_and_conquer's own
    incremental closed-neighbourhood removal never needs.

    A community larger than qubit_budget is handed to divide_and_conquer
    (weight-dense selector) rather than the chosen backend directly, so
    this function never asks a backend for more vertices than its
    budget, the same contract divide_and_conquer's own docstring states.
    """
    from qoregraph.preconditioning.patch import louvain_patches
    from qoregraph.solvers.dispatch import solve_independent_set

    communities = louvain_patches(graph, seed=seed)
    solution: set = set()
    for index, community in enumerate(communities):
        sub = graph.subgraph(community).copy()
        if qubit_budget is not None and sub.number_of_nodes() > qubit_budget:
            part = divide_and_conquer(
                sub,
                backend,
                k=qubit_budget,
                selector="weight-dense",
                seed=seed + index,
                qubit_budget=qubit_budget,
                dcqo_backend=dcqo_backend,
                engine=engine,
                dcqo_method=dcqo_method,
                mps_bond_dimension=mps_bond_dimension,
            )
        else:
            if backend == "dcqo":
                kwargs = {"dcqo_backend": dcqo_backend, "dcqo_method": dcqo_method, "mps_bond_dimension": mps_bond_dimension}
            elif backend in ("qaoa", "qaoa-layerwise", "adapt-qaoa", "qaoa-mps"):
                kwargs = {"engine": engine}
            else:
                kwargs = {}
            raw = solve_independent_set(sub, backend, seed=seed + index, qubit_budget=qubit_budget, **kwargs)
            part = repair_to_independent_set(sub, raw)
        solution.update(part)
    return repair_to_independent_set(graph, frozenset(solution))


__all__ = [
    "SELECTORS",
    "divide_and_conquer",
    "divide_by_community",
    "select_edge_sparse",
    "select_weight_biased",
    "select_weight_dense",
]
