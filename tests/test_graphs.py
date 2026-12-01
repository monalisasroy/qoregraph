"""Cross-checks for the graph object and its feasibility predicates.

Every downstream stage trusts is_independent_set, is_vertex_cover,
is_clique, and cut_value; a defect here would silently certify a wrong
answer everywhere, so each predicate is checked against a hand-worked
graph before any reduction rule is allowed to rely on it.
"""

from __future__ import annotations

import networkx as nx
import pytest

from qoregraph.graphs import (
    complement,
    cut_value,
    is_clique,
    is_independent_set,
    is_maximal_independent_set,
    is_vertex_cover,
    is_weighted,
    node_weight,
    total_node_weight,
    validate_nonnegative_weights,
    validate_simple_undirected,
)


def path_graph(n: int) -> nx.Graph:
    """A path on n vertices, 0 through n - 1, edges (i, i + 1)."""
    return nx.path_graph(n)


def test_independent_set_on_path():
    g = path_graph(5)  # 0-1-2-3-4
    assert is_independent_set(g, [0, 2, 4])
    assert not is_independent_set(g, [0, 1])
    assert is_independent_set(g, [])


def test_independent_set_rejects_missing_vertex():
    g = path_graph(3)
    assert not is_independent_set(g, [0, 99])


def test_maximal_independent_set():
    g = path_graph(5)  # 0-1-2-3-4
    assert is_maximal_independent_set(g, [0, 2, 4])
    # {0, 3} is independent but 1 could be added without touching 0's or
    # 3's coverage rule directly: check it is correctly flagged not maximal
    # because vertex 2 is adjacent to neither 0 nor... 2 is
    # adjacent to neither: recompute with a vertex free.
    assert not is_maximal_independent_set(g, [0])  # 2, 3, 4 all addable


def test_vertex_cover_on_path():
    g = path_graph(5)  # edges (0,1) (1,2) (2,3) (3,4)
    assert is_vertex_cover(g, [1, 3])
    assert not is_vertex_cover(g, [1])  # edge (2,3) and (3,4) uncovered
    assert is_vertex_cover(g, [0, 1, 2, 3, 4])


def test_vertex_cover_independent_set_are_complementary():
    g = nx.erdos_renyi_graph(12, 0.4, seed=7)
    independent = {0, 2, 5}
    if is_independent_set(g, independent):
        cover = set(g.nodes) - independent
        assert is_vertex_cover(g, cover)


def test_clique_on_triangle_plus_pendant():
    g = nx.Graph()
    g.add_edges_from([(0, 1), (1, 2), (0, 2), (2, 3)])
    assert is_clique(g, [0, 1, 2])
    assert not is_clique(g, [0, 1, 3])
    assert is_clique(g, [0])
    assert is_clique(g, [])


def test_clique_is_independent_set_of_complement():
    g = nx.erdos_renyi_graph(10, 0.5, seed=3)
    comp = complement(g)
    for candidate in [{0, 1, 2}, {3, 4}, {0, 5, 7}]:
        assert is_clique(g, candidate) == is_independent_set(comp, candidate)


def test_complement_carries_node_weight_not_edge_weight():
    g = nx.path_graph(4)
    nx.set_node_attributes(g, {0: 2.5, 1: 1.0, 2: 3.0, 3: 1.0}, "weight")
    nx.set_edge_attributes(g, 9.0, "weight")
    comp = complement(g)
    for v in g.nodes:
        assert node_weight(comp, v) == node_weight(g, v)
    for u, v in comp.edges:
        assert "weight" not in comp.edges[u, v]


def test_complement_is_involution():
    g = nx.erdos_renyi_graph(9, 0.35, seed=11)
    assert set(complement(complement(g)).edges) == set(g.edges)


def test_cut_value_matches_direct_count_unweighted():
    g = nx.cycle_graph(6)  # even cycle: alternating sides give a perfect cut
    even_side = {0, 2, 4}
    assert cut_value(g, even_side) == 6.0  # every edge crosses


def test_cut_value_zero_when_side_is_everything_or_nothing():
    g = nx.erdos_renyi_graph(8, 0.5, seed=4)
    assert cut_value(g, []) == 0.0
    assert cut_value(g, g.nodes) == 0.0


def test_cut_value_weighted():
    g = nx.Graph()
    g.add_edge(0, 1, weight=3.0)
    g.add_edge(1, 2, weight=5.0)
    g.add_edge(0, 2, weight=1.0)
    assert cut_value(g, [0]) == 3.0 + 1.0  # edges (0,1) and (0,2) cross
    assert cut_value(g, [0, 1]) == 5.0 + 1.0  # edges (1,2) and (0,2) cross


def test_node_weight_defaults_to_one():
    g = nx.path_graph(3)
    assert node_weight(g, 0) == 1.0
    assert total_node_weight(g, [0, 1, 2]) == 3.0


def test_is_weighted_detects_channel_independently():
    g = nx.path_graph(3)
    assert not is_weighted(g, "node")
    assert not is_weighted(g, "edge")
    g.nodes[0]["weight"] = 2.0
    assert is_weighted(g, "node")
    assert not is_weighted(g, "edge")


def test_is_weighted_rejects_bad_channel():
    g = nx.path_graph(2)
    with pytest.raises(ValueError):
        is_weighted(g, "vertex")


def test_validate_rejects_directed():
    g = nx.path_graph(3, create_using=nx.DiGraph)
    with pytest.raises(TypeError):
        validate_simple_undirected(g)


def test_validate_rejects_multigraph():
    g = nx.MultiGraph()
    g.add_edge(0, 1)
    with pytest.raises(TypeError):
        validate_simple_undirected(g)


def test_validate_rejects_selfloop():
    g = nx.path_graph(3)
    g.add_edge(1, 1)
    with pytest.raises(ValueError):
        validate_simple_undirected(g)


def test_validate_accepts_simple_undirected():
    g = nx.erdos_renyi_graph(6, 0.3, seed=1)
    validate_simple_undirected(g)  # must not raise


def test_validate_rejects_negative_node_weight():
    g = nx.path_graph(3)
    g.nodes[1]["weight"] = -2.0
    with pytest.raises(ValueError):
        validate_nonnegative_weights(g)


def test_validate_rejects_negative_edge_weight():
    g = nx.path_graph(3)
    g.edges[0, 1]["weight"] = -1.0
    with pytest.raises(ValueError):
        validate_nonnegative_weights(g)


def test_validate_accepts_default_and_positive_weights():
    g = nx.path_graph(3)
    g.nodes[0]["weight"] = 3.0
    validate_nonnegative_weights(g)  # must not raise
