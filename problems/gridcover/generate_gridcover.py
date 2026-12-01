"""Synthetic meshed-network instances for budgeted maximum coverage
(problem "maxcover"), structurally distinct from erdos-renyi's
uniform-random density and from mosetti's geometric grid: a power
network's own topology is neither. A transmission network is built
around a spanning backbone (every substation must be reachable) with a
small number of extra lines added for redundancy, not a dense random
graph; the meshing index mu = |E| - |V| + 1 (the cyclomatic number, the
standard measure of a network's own redundancy, 0 for a pure radial
tree) is the parameter that controls this directly, matching the
covering problem this engine's own module docstring
(qoregraph/coverage.py) cites as its motivation.

Construction: a uniformly random labelled spanning tree over n
vertices (n - 1 edges, the Pr\"ufer-sequence-equivalent random-parent
construction: vertex i attaches to a uniformly random earlier vertex
in a random permutation, which produces a uniformly random tree
topology, not a path or star), then mu extra edges added between
distinct, not-already-adjacent vertex pairs chosen uniformly at
random, for exactly n - 1 + mu edges total and cyclomatic number
exactly mu by construction (a connected graph's cyclomatic number is
|E| - |V| + 1 always; this module does not merely aim for mu, the
construction makes it exact, checked directly in
tests/test_generators.py-style fashion where this module's own
committed instances are verified against their own file).

Edge weights: weighted=False (the default) leaves every edge at
graphs.DEFAULT_WEIGHT, so budgeted coverage reduces to maximising the
number of covered lines, a special case this engine already
handles, not a limitation of this generator. weighted=True assigns
each edge an integer weight drawn uniformly from [WEIGHT_LO, WEIGHT_HI]
using a random.Random seeded on seed, the identical construction
problems.instances.assign_synthetic_weights already uses for node
weights, read for consistency rather than invented fresh; a power
line's own transmission capacity is the physical quantity this weight
represents, matching the sensor-placement problem
qoregraph/coverage.py's own module docstring cites, where a heavier line
carries more value once covered. Written to disk through the DIMACS
loader's own optional 4th edge-line token (problems/loaders.py, added
for this generator): "e u v w", which every previously committed, unweighted
gph file remains free of, so nothing here changes their own behaviour.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import networkx as nx

WEIGHT_LO = 1
WEIGHT_HI = 10


@dataclass(frozen=True)
class GridcoverInstance:
    graph: nx.Graph
    n: int
    mu: int
    seed: int
    weighted: bool = False


def gridcover_network(n: int, mu: int, seed: int = 1, weighted: bool = False) -> GridcoverInstance:
    """A random spanning tree over n vertices plus mu extra edges,
    cyclomatic number exactly mu, edges uniformly weighted (see the
    module's own docstring) when weighted=True.

    Raises
    ------
    ValueError
        If n is below 2, mu is negative, or mu exceeds the most extra
        edges a simple graph on n vertices can carry beyond a spanning
        tree (n choose 2, minus the n - 1 tree edges already placed).
    """
    if n < 2:
        raise ValueError(f"n must be at least 2, got {n}")
    if mu < 0:
        raise ValueError(f"mu must be at least 0, got {mu}")
    max_extra = n * (n - 1) // 2 - (n - 1)
    if mu > max_extra:
        raise ValueError(
            f"mu={mu} exceeds the most extra edges a simple graph on n={n} vertices can carry "
            f"beyond a spanning tree ({max_extra})"
        )

    rng = random.Random(seed)
    order = list(range(n))
    rng.shuffle(order)

    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    for i in range(1, n):
        parent = order[rng.randrange(i)]
        graph.add_edge(parent, order[i])

    added = 0
    while added < mu:
        u, v = rng.sample(range(n), 2)
        if not graph.has_edge(u, v):
            graph.add_edge(u, v)
            added += 1

    expected_mu = graph.number_of_edges() - graph.number_of_nodes() + 1
    assert expected_mu == mu, f"construction defect: cyclomatic number {expected_mu}, expected {mu}"

    if weighted:
        # A dedicated random.Random, not rng continued from the topology
        # draw above: topology and weight are independent choices, and
        # sharing 1 stream would make a weighted instance's own topology
        # depend on whether weighting was requested, breaking the
        # otherwise-exact match to its own unweighted twin at the same
        # (n, mu, seed).
        weight_rng = random.Random(seed)
        for u, v in graph.edges:
            graph.edges[u, v]["weight"] = float(weight_rng.randint(WEIGHT_LO, WEIGHT_HI))

    return GridcoverInstance(graph=graph, n=n, mu=mu, seed=seed, weighted=weighted)


__all__ = ["GridcoverInstance", "WEIGHT_HI", "WEIGHT_LO", "gridcover_network"]
