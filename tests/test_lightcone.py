"""Cross-checks for light-cone restriction against full-system simulation.

The central empirical question this file answers: exactly which radius
reproduces the full-graph correlator. radius = p is provably sufficient
(information cannot cross more than p hops in p layers) and every
trial here confirms it holds in practice, to 1e-9, not only in
principle. radius = p - 1 carries no such guarantee: an initial sweep
found it insufficient on every trial tried, but a second, independently
seeded sweep found several angle draws where it coincidentally matches
anyway (a specific gamma or beta can make a particular boundary
vertex's contribution vanish without the boundary being unnecessary in
general), so the claim defended here is the 1: p is
always sufficient, p - 1 is not always sufficient, not that p - 1 is
always wrong. light_cone_correlator's own default is radius = p, and
this file is what justifies trusting that default.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from qoregraph.quantum.lightcone import light_cone_correlator, light_cone_subgraph
from qoregraph.solvers.maxcut import maxcut_qubo
from qoregraph.quantum.ising import qubo_to_ising
from qoregraph.quantum.qaoa import correlator, gate_statevector
from qoregraph.reduction.reformulate import penalty_qubo, profit_cover_weighted_qubo


def _full_correlator(graph, qubo_builder, i, j, angles):
    model = qubo_to_ising(qubo_builder(graph))
    state = gate_statevector(model, angles)
    return correlator(state, model.n, model.index[i], model.index[j])


# --- light_cone_subgraph itself ----------------------------------------------


def test_light_cone_subgraph_radius_zero_is_just_the_sources():
    g = nx.path_graph(6)
    assert light_cone_subgraph(g, [2], 0) == {2}
    assert light_cone_subgraph(g, [2, 4], 0) == {2, 4}


def test_light_cone_subgraph_on_path():
    g = nx.path_graph(10)  # 0-1-2-...-9
    assert light_cone_subgraph(g, [5], 1) == {4, 5, 6}
    assert light_cone_subgraph(g, [5], 2) == {3, 4, 5, 6, 7}


def test_light_cone_subgraph_union_of_two_sources():
    g = nx.path_graph(10)
    cone = light_cone_subgraph(g, [1, 8], 1)
    assert cone == {0, 1, 2} | {7, 8, 9}


def test_light_cone_subgraph_stops_at_component_boundary():
    g = nx.Graph()
    g.add_edges_from([(0, 1), (1, 2)])
    g.add_node(9)  # disconnected
    assert light_cone_subgraph(g, [0], 10) == {0, 1, 2}  # never reaches 9


def test_light_cone_subgraph_full_graph_for_large_radius():
    g = nx.erdos_renyi_graph(10, 0.3, seed=1)
    cone = light_cone_subgraph(g, [0], 100)
    assert cone == set(nx.node_connected_component(g, 0))


# --- the radius sweep: p - 1 insufficient, p exactly correct ---------------


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("p", [1, 2, 3])
def test_radius_p_matches_full_system_exactly(seed, p):
    g = nx.erdos_renyi_graph(9, 0.4, seed=seed)
    rng = np.random.default_rng(seed * 100 + p)
    angles = list(rng.uniform(0, 2 * np.pi, size=2 * p))
    i, j = 0, 1
    full = _full_correlator(g, penalty_qubo, i, j, angles)
    restricted = light_cone_correlator(g, penalty_qubo, i, j, angles, radius=p)
    assert restricted == pytest.approx(full, abs=1e-9)


def test_radius_p_minus_one_is_not_always_sufficient():
    """The negative control, stated: radius p is a provable upper
    bound (information cannot cross more than p hops), so it is
    guaranteed sufficient and the test above checks that guarantee on
    every trial. radius p - 1 has no such guarantee, and an initial,
    finer-grained sweep found it insufficient in every 1 of 30
    graph/depth/angle combinations tried; parametrizing that sweep
    directly here turned out to be the wrong test, because it also
    found several angle draws where p - 1 happens to coincide with the
    full-system value regardless (a specific gamma or beta can make a
    boundary vertex's contribution vanish without that meaning the
    boundary is unnecessary in general). What is claimed, and
    checked here, is only that p - 1 fails at least sometimes across a
    batch, which is enough to confirm the radius-p test above is
    checking something real rather than passing regardless of radius.
    """
    mismatches = 0
    trials = 0
    for seed in range(10):
        g = nx.erdos_renyi_graph(9, 0.4, seed=seed)
        for p in (1, 2, 3):
            rng = np.random.default_rng(seed * 100 + p)
            angles = list(rng.uniform(0, 2 * np.pi, size=2 * p))
            full = _full_correlator(g, penalty_qubo, 0, 1, angles)
            restricted = light_cone_correlator(g, penalty_qubo, 0, 1, angles, radius=p - 1)
            trials += 1
            if abs(restricted - full) > 1e-6:
                mismatches += 1
    assert mismatches > 0, "radius p - 1 matched full-system on every trial; the test setup is not exercising the boundary"


@pytest.mark.parametrize("seed", range(6))
def test_radius_p_plus_one_is_a_safe_superset(seed):
    g = nx.erdos_renyi_graph(9, 0.4, seed=seed)
    p = 2
    rng = np.random.default_rng(seed)
    angles = list(rng.uniform(0, 2 * np.pi, size=2 * p))
    full = _full_correlator(g, penalty_qubo, 0, 1, angles)
    restricted = light_cone_correlator(g, penalty_qubo, 0, 1, angles, radius=p + 1)
    assert restricted == pytest.approx(full, abs=1e-9)


def test_default_radius_is_p():
    g = nx.erdos_renyi_graph(9, 0.4, seed=2)
    angles = [0.3, 0.6, 0.1, 0.5]  # p = 2
    full = _full_correlator(g, penalty_qubo, 0, 1, angles)
    default = light_cone_correlator(g, penalty_qubo, 0, 1, angles)  # no radius given
    assert default == pytest.approx(full, abs=1e-9)


# --- across QUBO routes and non-adjacent pairs -------------------------------


@pytest.mark.parametrize("seed", range(6))
def test_radius_p_holds_for_profit_route(seed):
    g = nx.erdos_renyi_graph(9, 0.4, seed=seed)
    p = 2
    rng = np.random.default_rng(seed)
    angles = list(rng.uniform(0, 2 * np.pi, size=2 * p))
    full = _full_correlator(g, profit_cover_weighted_qubo, 0, 1, angles)
    restricted = light_cone_correlator(g, profit_cover_weighted_qubo, 0, 1, angles, radius=p)
    assert restricted == pytest.approx(full, abs=1e-9)


@pytest.mark.parametrize("seed", range(6))
def test_radius_p_holds_for_maxcut(seed):
    g = nx.erdos_renyi_graph(9, 0.4, seed=seed)
    p = 2
    rng = np.random.default_rng(seed)
    angles = list(rng.uniform(0, 2 * np.pi, size=2 * p))
    full = _full_correlator(g, maxcut_qubo, 0, 1, angles)
    restricted = light_cone_correlator(g, maxcut_qubo, 0, 1, angles, radius=p)
    assert restricted == pytest.approx(full, abs=1e-9)


@pytest.mark.parametrize("pair", [(0, 3), (2, 7), (0, 8)])
def test_radius_p_holds_for_non_adjacent_pairs(pair):
    g = nx.erdos_renyi_graph(9, 0.35, seed=4)
    p = 2
    angles = [0.4, 0.5, 0.2, 0.3]
    i, j = pair
    full = _full_correlator(g, penalty_qubo, i, j, angles)
    restricted = light_cone_correlator(g, penalty_qubo, i, j, angles, radius=p)
    assert restricted == pytest.approx(full, abs=1e-9)


def test_light_cone_reaches_larger_kernels_than_full_simulation_alone():
    """The actual point of this module: a kernel too large for
    dense/gate full-system simulation is still tractable here, provided
    the light cone itself stays small. Uses a sparse instance so the
    light cone of 1 edge stays modest even though the whole graph does
    not fit under MAX_STATEVECTOR_N."""
    from qoregraph.quantum.qaoa import MAX_STATEVECTOR_N

    g = nx.random_regular_graph(3, MAX_STATEVECTOR_N + 10, seed=1)
    assert g.number_of_nodes() > MAX_STATEVECTOR_N
    edge = next(iter(g.edges))
    value = light_cone_correlator(g, penalty_qubo, edge[0], edge[1], [0.3, 0.5], radius=1)
    assert -1.0 - 1e-9 <= value <= 1.0 + 1e-9
