"""The graph object and the feasibility checks every stage trusts.

A qoregraph instance is a simple undirected graph with two optional weight
channels that are never conflated: a node weight, read by the
independent-set and clique family (MWIS, MWCL), and an edge weight, read
by Max-Cut. An unweighted instance is the weight-uniform special case,
node weight 1.0 or edge weight 1.0 throughout, not a separate code path.

The graph itself is a networkx.Graph; this module adds the weight
accessors and the feasibility predicates (is_independent_set,
is_vertex_cover, is_clique, cut_value) that the reduce, reformulate,
repair, and check stages all call rather than each re-deriving the
condition. A predicate here certifies exactly the property it is named
for, on the graph it is given, and nothing about optimality.
"""

from __future__ import annotations

from collections.abc import Iterable

import networkx as nx

DEFAULT_WEIGHT = 1.0


def node_weight(graph: nx.Graph, v) -> float:
    """The weight of a single vertex, defaulting to 1.0 when unset."""
    return float(graph.nodes[v].get("weight", DEFAULT_WEIGHT))


def edge_weight(graph: nx.Graph, u, v) -> float:
    """The weight of a single edge, defaulting to 1.0 when unset."""
    return float(graph.edges[u, v].get("weight", DEFAULT_WEIGHT))


def total_node_weight(graph: nx.Graph, vertices: Iterable) -> float:
    """Sum of vertex weights over a vertex subset; cardinality when unweighted."""
    return sum(node_weight(graph, v) for v in vertices)


def is_weighted(graph: nx.Graph, channel: str = "node") -> bool:
    """Whether any element carries a weight attribute other than the default.

    Parameters
    ----------
    channel : {"node", "edge"}
        Which weight channel to inspect.

    Raises
    ------
    ValueError
        If channel is neither "node" nor "edge".
    """
    if channel == "node":
        return any("weight" in data for _, data in graph.nodes(data=True))
    if channel == "edge":
        return any("weight" in data for _, _, data in graph.edges(data=True))
    raise ValueError(f'channel must be "node" or "edge", got {channel!r}')


def complement(graph: nx.Graph) -> nx.Graph:
    """The graph complement, carrying node weights across and dropping edge weights.

    Two vertices are adjacent in the complement exactly where they are not
    adjacent in graph (and are not the same vertex), so an independent set
    of the complement is a clique of graph and conversely; this identity is
    what lets the maximum-clique family reuse the maximum-independent-set
    engine. Node weight transfers unchanged, because MWCL and MWIS read the
    same per-vertex weight. Edge weight does not transfer: it names a
    Max-Cut instance, and Max-Cut is not carried through the complement.
    """
    comp = nx.complement(graph)
    for v in graph.nodes:
        if "weight" in graph.nodes[v]:
            comp.nodes[v]["weight"] = graph.nodes[v]["weight"]
    return comp


def is_independent_set(graph: nx.Graph, vertices: Iterable) -> bool:
    """Whether vertices contains no two adjacent vertices of graph.

    A repeated vertex or a vertex absent from graph is a defect the caller
    should not produce; both are still handled here.
    """
    seen: set = set()
    for v in vertices:
        if v not in graph:
            return False
        seen.add(v)
    for u, v in graph.subgraph(seen).edges:
        return False
    return True


def is_maximal_independent_set(graph: nx.Graph, vertices: Iterable) -> bool:
    """Whether vertices is independent and no outside vertex can be added.

    Maximality, not maximum-ness: a maximal set admits no free extension,
    which is the property repair guarantees; only an exact or certified
    baseline speaks to maximum size.
    """
    subset = set(vertices)
    if not is_independent_set(graph, subset):
        return False
    covered = subset | {u for v in subset for u in graph.neighbors(v)}
    return covered == set(graph.nodes)


def is_vertex_cover(graph: nx.Graph, vertices: Iterable) -> bool:
    """Whether every edge of graph has at least one endpoint in vertices."""
    subset = set(vertices)
    return all(u in subset or v in subset for u, v in graph.edges)


def is_clique(graph: nx.Graph, vertices: Iterable) -> bool:
    """Whether every pair of vertices in the subset is adjacent in graph.

    Equivalent to is_independent_set on the complement, checked
    here rather than by complementing, so a caller already holding graph
    does not pay for a complement it does not otherwise need.
    """
    subset = list(vertices)
    for v in subset:
        if v not in graph:
            return False
    for i, u in enumerate(subset):
        for v in subset[i + 1 :]:
            if not graph.has_edge(u, v):
                return False
    return True


def cut_value(graph: nx.Graph, side: Iterable) -> float:
    """The weighted Max-Cut value of the bipartition (side, V minus side).

    Sums the edge weight of every edge with exactly one endpoint in side;
    an edge with both or neither endpoint in side contributes 0, matching
    C(z) = (1/2) sum_(i,j) w_ij (1 - z_i z_j) with z_i = -1 for i in side.
    """
    side_set = set(side)
    total = 0.0
    for u, v, data in graph.edges(data=True):
        if (u in side_set) != (v in side_set):
            total += float(data.get("weight", DEFAULT_WEIGHT))
    return total


def coverage_value(graph: nx.Graph, chosen: Iterable) -> float:
    """The budgeted-maximum-coverage value of chosen: the weight of
    every edge with at least 1 endpoint in chosen, each edge counted
    once regardless of whether 1 or both endpoints are chosen.

    Equals coverage.CoverageObjective's own reward term R(x) exactly
    (coverage.py's own docstring derives this by inclusion-exclusion
    and tests/test_coverage.py checks it directly); computed here
    straight from the graph's edges, independent of budget or any
    penalty strength, the way cut_value above is Max-Cut's own reported
    value regardless of which QUBO route produced a candidate.
    """
    chosen_set = set(chosen)
    total = 0.0
    for u, v, data in graph.edges(data=True):
        if u in chosen_set or v in chosen_set:
            total += float(data.get("weight", DEFAULT_WEIGHT))
    return total


def validate_nonnegative_weights(graph: nx.Graph) -> None:
    """Reject a negative node or edge weight.

    The isolated-vertex reduction rule and the penalty reformulation's
    lambda bound both assume weight is non-negative; called once at the
    boundary where an instance enters, alongside validate_simple_undirected.

    Raises
    ------
    ValueError
        If any node or edge carries a negative weight.
    """
    for v, data in graph.nodes(data=True):
        w = data.get("weight", DEFAULT_WEIGHT)
        if w < 0:
            raise ValueError(f"node {v!r} carries negative weight {w}; weights must be non-negative")
    for u, v, data in graph.edges(data=True):
        w = data.get("weight", DEFAULT_WEIGHT)
        if w < 0:
            raise ValueError(f"edge ({u!r}, {v!r}) carries negative weight {w}; weights must be non-negative")


def validate_simple_undirected(graph: nx.Graph) -> None:
    """Reject a directed graph, a multigraph, or a graph carrying a self-loop.

    Every reduction, reformulation, and repair rule in this package assumes
    a simple undirected graph; called once at the boundary where an
    instance enters, per the loaders and generators, not re-checked by
    every downstream function.

    Raises
    ------
    TypeError
        If graph is directed or allows parallel edges.
    ValueError
        If graph carries a self-loop.
    """
    if graph.is_directed():
        raise TypeError("qoregraph instances must be undirected")
    if graph.is_multigraph():
        raise TypeError("qoregraph instances must be simple graphs, not multigraphs")
    if nx.number_of_selfloops(graph) > 0:
        loops = list(nx.nodes_with_selfloops(graph))
        raise ValueError(f"graph carries self-loop(s) at {loops}, which no rule here handles")
