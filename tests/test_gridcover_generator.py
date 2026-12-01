"""Cross-checks for problems/gridcover/generate_gridcover.py, previously
untested (checked directly: no file, no other test references
gridcover_network or GridcoverInstance), and for the 2 new committed
weighted gridcover instances.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "problems" / "gridcover"))
from generate_gridcover import WEIGHT_HI, WEIGHT_LO, gridcover_network  # noqa: E402

from qoregraph.graphs import DEFAULT_WEIGHT, edge_weight
from qoregraph.problems.instances import load_problem


@pytest.mark.parametrize("n,mu,seed", [(8, 1, 1), (16, 3, 1), (24, 5, 1), (12, 0, 2)])
def test_cyclomatic_number_is_exact(n, mu, seed):
    inst = gridcover_network(n, mu, seed=seed)
    m = inst.graph.number_of_edges()
    assert m - n + 1 == mu


def test_the_graph_is_connected():
    """A spanning tree plus extra edges is connected by construction;
    checked directly, not only assumed from the build order."""
    import networkx as nx

    inst = gridcover_network(20, 4, seed=3)
    assert nx.is_connected(inst.graph)


def test_unweighted_is_the_default_and_every_edge_is_default_weight():
    inst = gridcover_network(10, 2, seed=1)
    assert inst.weighted is False
    for u, v in inst.graph.edges:
        assert edge_weight(inst.graph, u, v) == DEFAULT_WEIGHT


def test_weighted_assigns_a_weight_in_the_stated_range_to_every_edge():
    inst = gridcover_network(10, 2, seed=1, weighted=True)
    assert inst.weighted is True
    for u, v in inst.graph.edges:
        w = edge_weight(inst.graph, u, v)
        assert WEIGHT_LO <= w <= WEIGHT_HI
        assert w == int(w)  # integer-valued, per the module's own docstring


def test_weighted_and_unweighted_share_the_identical_topology():
    """weighted=True must not perturb which edges exist, only their
    weight; checked directly on the edge sets, although the
    generator shares the same topology-construction code path."""
    unweighted = gridcover_network(14, 3, seed=5, weighted=False)
    weighted = gridcover_network(14, 3, seed=5, weighted=True)
    assert set(unweighted.graph.edges()) == set(weighted.graph.edges())


def test_weighted_generation_is_reproducible():
    first = gridcover_network(12, 2, seed=7, weighted=True)
    second = gridcover_network(12, 2, seed=7, weighted=True)
    w1 = sorted(first.graph.edges(data="weight"))
    w2 = sorted(second.graph.edges(data="weight"))
    assert w1 == w2


def test_a_different_seed_gives_different_weights():
    first = gridcover_network(12, 2, seed=1, weighted=True)
    second = gridcover_network(12, 2, seed=2, weighted=True)
    w1 = sorted(first.graph.edges(data="weight"))
    w2 = sorted(second.graph.edges(data="weight"))
    assert w1 != w2


def test_mu_zero_is_a_tree_with_no_cycles():
    inst = gridcover_network(10, 0, seed=1)
    assert inst.graph.number_of_edges() == 9


def test_mu_above_the_maximum_extra_edges_is_refused():
    with pytest.raises(ValueError, match="exceeds the most extra edges"):
        gridcover_network(4, 10, seed=1)


def test_n_below_2_is_refused():
    with pytest.raises(ValueError, match="n must be at least 2"):
        gridcover_network(1, 0, seed=1)


def test_negative_mu_is_refused():
    with pytest.raises(ValueError, match="mu must be at least 0"):
        gridcover_network(5, -1, seed=1)


# --- the 2 committed weighted instances: loadable, and match PROVENANCE.md ---


def test_committed_weighted_n16_instance_loads_and_matches_provenance():
    instance = load_problem("problems/gridcover/gridnet_n16_mu3_s1_w.toml")
    graph = instance.build_graph()
    assert graph.number_of_nodes() == 16
    assert graph.number_of_edges() == 18
    assert graph.number_of_edges() - graph.number_of_nodes() + 1 == 3  # mu = 3
    assert instance.budget == 5
    weights = {edge_weight(graph, u, v) for u, v in graph.edges}
    assert weights != {DEFAULT_WEIGHT}, "the committed instance must carry real, non-default weights"


def test_committed_weighted_n16_instance_matches_its_certified_optimum():
    from qoregraph.graphs import coverage_value
    from qoregraph.solvers.baselines import highs_max_coverage
    from qoregraph.solvers.exact import exact_max_coverage

    instance = load_problem("problems/gridcover/gridnet_n16_mu3_s1_w.toml")
    graph = instance.build_graph()
    exact = exact_max_coverage(graph, instance.budget)
    milp = highs_max_coverage(graph, instance.budget)
    assert coverage_value(graph, exact.vertices) == pytest.approx(95.0)
    assert coverage_value(graph, milp) == pytest.approx(95.0)


def test_committed_weighted_n24_instance_loads_and_matches_provenance():
    instance = load_problem("problems/gridcover/gridnet_n24_mu5_s1_w.toml")
    graph = instance.build_graph()
    assert graph.number_of_nodes() == 24
    assert graph.number_of_edges() == 28
    assert graph.number_of_edges() - graph.number_of_nodes() + 1 == 5  # mu = 5
    assert instance.budget == 8
    weights = {edge_weight(graph, u, v) for u, v in graph.edges}
    assert weights != {DEFAULT_WEIGHT}


def test_committed_weighted_n24_instance_matches_its_certified_optimum():
    from qoregraph.graphs import coverage_value
    from qoregraph.solvers.baselines import highs_max_coverage

    instance = load_problem("problems/gridcover/gridnet_n24_mu5_s1_w.toml")
    graph = instance.build_graph()
    milp = highs_max_coverage(graph, instance.budget)
    assert coverage_value(graph, milp) == pytest.approx(139.0)
