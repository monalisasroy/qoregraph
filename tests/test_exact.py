"""Hand-worked cross-checks for the exhaustive-search reference engine.

Each test fixes a graph small enough to verify its optimum by inspection,
so a defect in the bitmask search shows up against an answer known
independently of the code, beyond another run of the same
code. The duality tests then use these already-trusted searches to
confirm MVC(G) = total_weight(G) - MWIS(G) and MAXCL(G) = MWIS(complement(G))
on random instances, which is exactly the identity the production
pipeline's complement routing depends on.
"""

from __future__ import annotations

import networkx as nx
import pytest

from qoregraph.solvers.exact import (
    MAX_EXACT_N,
    exact_max_clique,
    exact_max_cut,
    exact_max_independent_set,
    exact_min_vertex_cover,
)
from qoregraph.graphs import complement, is_clique, is_independent_set, is_vertex_cover, total_node_weight


def star_graph(leaves: int) -> nx.Graph:
    """Vertex 0 is the centre, 1 through leaves are the leaves."""
    g = nx.star_graph(leaves)  # networkx star_graph(n) makes n+1 nodes, 0 the centre
    return g


def test_mis_on_path():
    g = nx.path_graph(5)  # 0-1-2-3-4
    result = exact_max_independent_set(g)
    assert result.value == 3.0
    assert is_independent_set(g, result.vertices)
    assert result.vertices == frozenset({0, 2, 4})


def test_mis_on_star_picks_all_leaves():
    g = star_graph(4)  # centre 0, leaves 1..4
    result = exact_max_independent_set(g)
    assert result.value == 4.0
    assert result.vertices == frozenset({1, 2, 3, 4})


def test_mis_on_complete_graph_is_one_vertex():
    g = nx.complete_graph(5)
    result = exact_max_independent_set(g)
    assert result.value == 1.0
    assert len(result.vertices) == 1


def test_mis_on_odd_cycle():
    g = nx.cycle_graph(5)
    result = exact_max_independent_set(g)
    assert result.value == 2.0  # floor(5 / 2)
    assert is_independent_set(g, result.vertices)


def test_weighted_mis_prefers_heavy_vertex_over_light_pair():
    g = nx.path_graph(3)  # 0-1-2
    nx.set_node_attributes(g, {0: 1.0, 1: 10.0, 2: 1.0}, "weight")
    result = exact_max_independent_set(g)
    assert result.vertices == frozenset({1})
    assert result.value == 10.0


def test_mvc_on_path():
    g = nx.path_graph(5)  # edges (0,1)(1,2)(2,3)(3,4)
    result = exact_min_vertex_cover(g)
    assert result.value == 2.0
    assert is_vertex_cover(g, result.vertices)
    assert result.vertices == frozenset({1, 3})


def test_mvc_on_star_is_the_centre():
    g = star_graph(4)
    result = exact_min_vertex_cover(g)
    assert result.value == 1.0
    assert result.vertices == frozenset({0})


def test_clique_on_triangle_plus_isolated_vertex():
    g = nx.Graph()
    g.add_edges_from([(0, 1), (1, 2), (0, 2)])
    g.add_node(3)  # isolated
    clique = exact_max_clique(g)
    assert clique.value == 3.0
    assert is_clique(g, clique.vertices)
    independent = exact_max_independent_set(g)
    assert independent.value == 2.0  # vertex 3 plus one triangle vertex


def test_clique_on_complete_graph_is_everything():
    g = nx.complete_graph(4)
    result = exact_max_clique(g)
    assert result.value == 4.0
    assert result.vertices == frozenset(g.nodes)


def test_clique_on_odd_cycle_is_just_an_edge():
    g = nx.cycle_graph(5)  # triangle-free
    result = exact_max_clique(g)
    assert result.value == 2.0


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_mvc_and_mis_are_dual_on_random_graphs(seed):
    g = nx.erdos_renyi_graph(11, 0.4, seed=seed)
    mis = exact_max_independent_set(g)
    mvc = exact_min_vertex_cover(g)
    total = total_node_weight(g, g.nodes)
    assert mvc.value == pytest.approx(total - mis.value)
    assert is_vertex_cover(g, mvc.vertices)
    assert is_independent_set(g, mis.vertices)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_weighted_mvc_and_mwis_are_dual(seed):
    g = nx.erdos_renyi_graph(10, 0.5, seed=seed)
    rng_weights = {v: 1.0 + (v * seed % 7) for v in g.nodes}
    nx.set_node_attributes(g, rng_weights, "weight")
    mis = exact_max_independent_set(g)
    mvc = exact_min_vertex_cover(g)
    total = total_node_weight(g, g.nodes)
    assert mvc.value == pytest.approx(total - mis.value)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5, 6])
def test_maxclique_equals_mwis_of_complement(seed):
    """The identity the production reduce-reformulate-repair pipeline relies
    on for MAXCL and MWCL: this is checked here between 2 independently
    run searches, a direct clique search and an independent-set search on
    the complement graph.
    """
    g = nx.erdos_renyi_graph(10, 0.45, seed=seed)
    direct_clique = exact_max_clique(g)
    via_complement = exact_max_independent_set(complement(g))
    assert direct_clique.value == pytest.approx(via_complement.value)
    assert direct_clique.vertices == via_complement.vertices
    assert is_clique(g, via_complement.vertices)


def test_maxcut_on_even_cycle_is_perfect():
    g = nx.cycle_graph(6)
    side, value = exact_max_cut(g)
    assert value == 6.0
    for u, v in g.edges:
        assert (u in side) != (v in side)


def test_maxcut_on_triangle():
    g = nx.complete_graph(3)
    _, value = exact_max_cut(g)
    assert value == 2.0  # 1 vertex against 2, cutting exactly 2 of the 3 edges


def test_maxcut_on_k4():
    g = nx.complete_graph(4)
    _, value = exact_max_cut(g)
    assert value == 4.0  # a 2-2 split cuts 4 of the 6 edges


def test_maxcut_weighted():
    g = nx.Graph()
    g.add_edge(0, 1, weight=1.0)
    g.add_edge(1, 2, weight=100.0)
    g.add_edge(0, 2, weight=1.0)
    side, value = exact_max_cut(g)
    assert value == 101.0  # separate vertex 1 from {0, 2} to keep the heavy edge cut
    assert (1 in side) != (0 in side)
    assert (1 in side) != (2 in side)


def test_guard_rejects_n_above_cap():
    g = nx.complete_graph(MAX_EXACT_N + 1)
    with pytest.raises(ValueError):
        exact_max_independent_set(g)
    with pytest.raises(ValueError):
        exact_max_clique(g)
    with pytest.raises(ValueError):
        exact_min_vertex_cover(g)
    with pytest.raises(ValueError):
        exact_max_cut(g)


def test_empty_graph_has_empty_mis_and_full_cover_is_trivial():
    g = nx.Graph()
    g.add_nodes_from(range(4))  # no edges
    mis = exact_max_independent_set(g)
    assert mis.value == 4.0
    mvc = exact_min_vertex_cover(g)
    assert mvc.value == 0.0
