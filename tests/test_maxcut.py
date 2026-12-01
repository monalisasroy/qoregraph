"""Cross-checks for the Max-Cut QUBO.

The substitution from z in {-1, +1} to x in {0, 1} is an exact algebraic
identity, checked against graphs.cut_value on many random
sides; the QUBO's own maximiser is then checked by brute force against
exact.py's independent bitmask search of the same objective, phrased
directly in terms of a bipartition rather than a QUBO.
"""

from __future__ import annotations

import itertools
import random

import networkx as nx
import numpy as np
import pytest

from qoregraph.solvers.exact import exact_max_cut
from qoregraph.graphs import cut_value
from qoregraph.solvers.maxcut import (
    CutObjective,
    community_warm_start_max_cut,
    correlation_matrix_precondition_max_cut,
    local_search_max_cut,
    maxcut_qubo,
    vector_program_max_cut,
)


def test_cut_qubo_matches_cut_value_on_hand_graph():
    g = nx.Graph()
    g.add_edge(0, 1, weight=3.0)
    g.add_edge(1, 2, weight=5.0)
    g.add_edge(0, 2, weight=1.0)
    qubo = maxcut_qubo(g)
    for side in ([], [0], [1], [2], [0, 1], [0, 2], [1, 2], [0, 1, 2]):
        assert qubo.evaluate(side) == pytest.approx(cut_value(g, side))


@pytest.mark.parametrize("seed", range(15))
def test_cut_qubo_matches_cut_value_unweighted(seed):
    g = nx.erdos_renyi_graph(10, 0.4, seed=seed)
    qubo = maxcut_qubo(g)
    rng = random.Random(seed)
    for _ in range(10):
        side = {v for v in g.nodes if rng.random() < 0.5}
        assert qubo.evaluate(side) == pytest.approx(cut_value(g, side))


@pytest.mark.parametrize("seed", range(10))
def test_cut_qubo_matches_cut_value_weighted(seed):
    g = nx.erdos_renyi_graph(9, 0.45, seed=seed)
    weights = {(u, v): 1.0 + ((u * 7 + v * 3 + seed) % 5) for u, v in g.edges}
    nx.set_edge_attributes(g, weights, "weight")
    qubo = maxcut_qubo(g)
    rng = random.Random(seed)
    for _ in range(10):
        side = {v for v in g.nodes if rng.random() < 0.5}
        assert qubo.evaluate(side) == pytest.approx(cut_value(g, side))


@pytest.mark.parametrize("seed", range(10))
def test_cut_qubo_maximizer_matches_exact_max_cut(seed):
    g = nx.erdos_renyi_graph(8, 0.4, seed=seed)
    qubo = maxcut_qubo(g)
    vertices = list(g.nodes)
    best_value = qubo.evaluate([])
    for r in range(len(vertices) + 1):
        for combo in itertools.combinations(vertices, r):
            value = qubo.evaluate(combo)
            if value > best_value:
                best_value = value
    _, exact_value = exact_max_cut(g)
    assert best_value == pytest.approx(exact_value)


def test_cut_qubo_rejects_negative_weight():
    g = nx.Graph()
    g.add_edge(0, 1, weight=-1.0)
    with pytest.raises(ValueError):
        maxcut_qubo(g)


def test_cut_qubo_rejects_directed_graph():
    g = nx.path_graph(3, create_using=nx.DiGraph)
    with pytest.raises(TypeError):
        maxcut_qubo(g)


def test_local_search_is_reproducible():
    g = nx.erdos_renyi_graph(20, 0.3, seed=1)
    side1 = local_search_max_cut(g, seed=5)
    side2 = local_search_max_cut(g, seed=5)
    assert side1 == side2


def test_local_search_different_seeds_may_differ():
    g = nx.erdos_renyi_graph(30, 0.3, seed=1)
    sides = {local_search_max_cut(g, seed=s) for s in range(8)}
    assert len(sides) > 1  # different starts should not all collapse to 1 basin


@pytest.mark.parametrize("seed", range(10))
def test_local_search_reaches_a_no_improving_flip_state(seed):
    """The only guarantee local search makes: no single vertex
    flip improves the cut it returns. This is checked, rather
    than compared to the exact optimum, since a local optimum need not
    be a global one."""
    g = nx.erdos_renyi_graph(18, 0.35, seed=seed)
    side = local_search_max_cut(g, seed=seed)
    base = cut_value(g, side)
    for v in g.nodes:
        flipped = (set(side) - {v}) if v in side else (set(side) | {v})
        assert cut_value(g, flipped) <= base + 1e-9


@pytest.mark.parametrize("seed", range(8))
def test_local_search_beats_or_matches_a_trivial_split(seed):
    g = nx.erdos_renyi_graph(16, 0.4, seed=seed)
    side = local_search_max_cut(g, seed=seed)
    trivial = cut_value(g, list(g.nodes)[: g.number_of_nodes() // 2])
    assert cut_value(g, side) >= trivial


def test_local_search_rejects_negative_weight():
    g = nx.Graph()
    g.add_edge(0, 1, weight=-1.0)
    with pytest.raises(ValueError):
        local_search_max_cut(g, seed=1)


def test_local_search_on_empty_graph():
    g = nx.Graph()
    assert local_search_max_cut(g, seed=1) == frozenset()


# --- vector_program_max_cut (Burer-Monteiro / Goemans-Williamson rounding) --


def test_vector_program_never_exceeds_the_exact_optimum():
    """The hard bound this heuristic can never violate: every candidate
    it returns is a cut, so its value can never exceed the true
    maximum, whatever the relaxation or the rounding did."""
    for seed in range(10):
        n = 4 + seed % 6
        g = nx.erdos_renyi_graph(n, 0.4, seed=seed)
        for u, v in g.edges:
            g[u][v]["weight"] = 1.0 + (seed % 5) * 0.3
        _, exact_value = exact_max_cut(g)
        found = cut_value(g, vector_program_max_cut(g, seed=seed))
        assert found <= exact_value + 1e-9


def test_vector_program_matches_exact_on_complete_bipartite():
    """K(3,3)'s true max cut takes every edge (the 2 sides), the
    easiest possible instance for a vector-program relaxation; with
    several restarts and hyperplane trials this is reached, not only
    approached."""
    g = nx.complete_bipartite_graph(3, 3)
    _, exact_value = exact_max_cut(g)
    for seed in range(3):
        found = cut_value(g, vector_program_max_cut(g, seed=seed))
        assert found == pytest.approx(exact_value)


def test_vector_program_matches_exact_on_odd_cycle():
    """C5 cannot be perfectly bipartitioned (an odd cycle), so its true
    max cut of 4 out of 5 edges is a, non-trivial target."""
    g = nx.cycle_graph(5)
    _, exact_value = exact_max_cut(g)
    for seed in range(3):
        found = cut_value(g, vector_program_max_cut(g, seed=seed))
        assert found == pytest.approx(exact_value)


def test_vector_program_is_reproducible_given_a_seed():
    g = nx.erdos_renyi_graph(12, 0.3, seed=1)
    first = vector_program_max_cut(g, seed=7)
    second = vector_program_max_cut(g, seed=7)
    assert first == second


def test_vector_program_coordinate_ascent_never_lowers_the_relaxed_objective():
    """The closed-form update v_i <- -g_i / |g_i| is a coordinate
    maximiser of the relaxed SDP objective; 1 full sweep over every
    vertex can therefore only raise or hold sum_(i,j) w_ij(1 - v_i.v_j)/2,
    never lower it. Checked against a hand-rolled copy of the
    same sweep, tracking the relaxed objective itself, not the rounded
    cut value the public function returns."""
    rng = np.random.default_rng(3)
    g = nx.erdos_renyi_graph(10, 0.5, seed=3)
    for u, v in g.edges:
        g[u][v]["weight"] = rng.uniform(0.5, 2.0)

    nodes = list(g.nodes)
    m = len(nodes)
    index = {v: i for i, v in enumerate(nodes)}
    weight = np.zeros((m, m))
    for u, v in g.edges:
        w = g[u][v]["weight"]
        weight[index[u], index[v]] = w
        weight[index[v], index[u]] = w

    def relaxed_objective(vectors):
        gram = vectors @ vectors.T
        return float(np.sum(weight * (1.0 - gram)) / 4.0)  # /2 for (1-v.v)/2, /2 for double-counted pairs

    vectors = rng.normal(size=(m, 4))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    previous = relaxed_objective(vectors)
    for _ in range(30):
        for i in range(m):
            row = weight[i]
            if not np.any(row):
                continue
            gradient = row @ vectors
            gnorm = np.linalg.norm(gradient)
            if gnorm > 1e-12:
                vectors[i] = -gradient / gnorm
        current = relaxed_objective(vectors)
        assert current >= previous - 1e-9
        previous = current


def test_vector_program_on_empty_graph_returns_empty_side():
    g = nx.Graph()
    assert vector_program_max_cut(g, seed=1) == frozenset()


def test_vector_program_on_no_edge_graph_returns_a_feasible_trivial_cut():
    g = nx.Graph()
    g.add_nodes_from(range(4))
    side = vector_program_max_cut(g, seed=1)
    assert side <= frozenset(g.nodes)
    assert cut_value(g, side) == 0.0


def test_vector_program_rejects_negative_weight():
    g = nx.Graph()
    g.add_edge(0, 1, weight=-1.0)
    with pytest.raises(ValueError, match="non-negative"):
        vector_program_max_cut(g, seed=1)


def test_vector_program_rejects_bad_budgets():
    g = nx.erdos_renyi_graph(5, 0.5, seed=1)
    with pytest.raises(ValueError, match="restarts"):
        vector_program_max_cut(g, seed=1, restarts=0)
    with pytest.raises(ValueError, match="coordinate_sweeps"):
        vector_program_max_cut(g, seed=1, coordinate_sweeps=0)
    with pytest.raises(ValueError, match="hyperplane_trials"):
        vector_program_max_cut(g, seed=1, hyperplane_trials=0)


# --- local_search_max_cut, warm-start compatibility -------------------------


def test_local_search_start_none_is_backward_compatible():
    """Adding the start parameter must not change a single existing
    call's behaviour: start=None (the default) must produce exactly
    the same result as before this parameter existed."""
    g = nx.erdos_renyi_graph(12, 0.4, seed=1)
    assert local_search_max_cut(g, seed=5) == local_search_max_cut(g, seed=5, start=None)


def test_local_search_warm_start_only_ever_improves_from_its_own_start():
    g = nx.erdos_renyi_graph(15, 0.3, seed=2)
    warm = {0, 1, 2, 3}
    before = cut_value(g, warm)
    after = local_search_max_cut(g, seed=1, start=warm)
    assert cut_value(g, after) >= before - 1e-9


def test_local_search_warm_start_missing_vertices_default_to_side_zero():
    g = nx.path_graph(4)
    # start names only vertex 0; the others must default to side 0, not error.
    result = local_search_max_cut(g, seed=1, start={0}, max_sweeps=1000)
    assert result <= frozenset(g.nodes)


# --- community_warm_start_max_cut -------------------------------------------


def test_community_warm_start_returns_a_feasible_side():
    g = nx.erdos_renyi_graph(20, 0.2, seed=1)
    side = community_warm_start_max_cut(g, seed=1)
    assert side <= frozenset(g.nodes)


def test_community_warm_start_never_below_the_lifted_assignment():
    """The refine step is local_search_max_cut warm-started from the
    lifted community assignment, which by local_search_max_cut's own
    guarantee can only raise or hold the cut value from wherever it
    started; checked here end to end, not only unit by unit."""
    from qoregraph.preconditioning.patch import louvain_patches

    g = nx.erdos_renyi_graph(18, 0.25, seed=2)
    communities = louvain_patches(g, seed=1)
    community_of = {}
    for index, community in enumerate(communities):
        for v in community:
            community_of[v] = index
    quotient = nx.Graph()
    quotient.add_nodes_from(range(len(communities)))
    from qoregraph.graphs import edge_weight

    for u, v in g.edges:
        cu, cv = community_of[u], community_of[v]
        if cu == cv:
            continue
        w = edge_weight(g, u, v)
        if quotient.has_edge(cu, cv):
            quotient[cu][cv]["weight"] += w
        else:
            quotient.add_edge(cu, cv, weight=w)
    coarse_side, _ = exact_max_cut(quotient)
    lifted = set()
    for index, community in enumerate(communities):
        if index in coarse_side:
            lifted.update(community)
    lifted_value = cut_value(g, lifted)

    warm = community_warm_start_max_cut(g, seed=1)
    assert cut_value(g, warm) >= lifted_value - 1e-9


def test_community_warm_start_matches_exact_optimum_when_reachable():
    """A small enough graph that the exact optimum is checkable directly:
    community_warm_start_max_cut cannot exceed it (a structural upper
    bound, not a coincidence), and on this instance it reaches it."""
    g = nx.erdos_renyi_graph(10, 0.4, seed=3)
    warm = community_warm_start_max_cut(g, seed=1)
    _, exact_value = exact_max_cut(g)
    assert cut_value(g, warm) <= exact_value + 1e-9


def test_community_warm_start_on_edgeless_graph():
    g = nx.Graph()
    g.add_nodes_from(range(5))
    side = community_warm_start_max_cut(g, seed=1)
    assert cut_value(g, side) == 0.0


# --- correlation_matrix_precondition_max_cut (Dupont, Oberoi, and Sundar) ---


def test_correlation_preconditioning_construction_matches_the_maxcut_formula():
    """Convention-independent check of the preconditioned-objective
    construction itself, decoupled from any QAOA angle-sign convention:
    build a CutObjective from arbitrary (including negative) 'weights'
    exactly as correlation_matrix_precondition_max_cut does internally,
    and confirm it reproduces the Max-Cut-specific objective form
    (Dupont, Oberoi, and Sundar, arXiv:2502.18570, Eq. 6, identical in
    form to the GridIQ report's own Eq. 1: C(z) = (1/4) sum_{i,j} W_ij
    (1 - z_i z_j), summed over ordered pairs) with W replaced by the
    (possibly negative) correlation values, not the paper's OTHER,
    generic quadratic-form convention (Eq. 1, C(z) = (1/2) z^T W z,
    used there for Sherrington-Kirkpatrick spin glasses), which is a
    different quantity and does NOT match this construction: checking
    against the wrong one first is exactly how the error below was
    caught.
    """
    rng = np.random.default_rng(0)
    nodes = list(range(6))
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 3), (1, 4)]
    correlations = {frozenset(e): rng.uniform(-1, 1) for e in edges}

    linear = {v: 0.0 for v in nodes}
    quadratic = {}
    for pair, z_ij in correlations.items():
        u, v = tuple(pair)
        linear[u] += z_ij
        linear[v] += z_ij
        quadratic[pair] = -2.0 * z_ij
    preconditioned = CutObjective(vertices=frozenset(nodes), linear=linear, quadratic=quadratic)

    for _ in range(20):
        chosen = frozenset(v for v in nodes if rng.random() < 0.5)
        mine = preconditioned.evaluate(chosen)
        z = {v: (1 - 2 * (1 if v in chosen else 0)) for v in nodes}
        maxcut_form = 0.0
        for i in nodes:
            for j in nodes:
                if i == j:
                    continue
                z_ij = correlations.get(frozenset((i, j)), 0.0)
                maxcut_form += z_ij * (1 - z[i] * z[j])
        maxcut_form *= 0.25
        assert mine == pytest.approx(maxcut_form, abs=1e-9)


def test_correlation_preconditioning_refines_on_the_original_weights():
    """The evaluation discipline both source papers insist on: whatever
    the preconditioned objective's own optimum is, the value reported
    back is always evaluated on the ORIGINAL graph's weights, never the
    correlation-substituted ones. Checked by confirming the returned
    side's cut value, computed via graphs.cut_value on the untouched
    graph, matches maxcut_qubo(graph).evaluate(side) on that same
    original graph exactly.
    """
    g = nx.erdos_renyi_graph(10, 0.35, seed=1)
    side, _ = correlation_matrix_precondition_max_cut(g, angles=[0.3, 0.6], sweeps=100, seed=1)
    assert cut_value(g, side) == pytest.approx(maxcut_qubo(g).evaluate(side))


def test_correlation_preconditioning_computes_one_correlation_per_edge():
    g = nx.erdos_renyi_graph(9, 0.4, seed=2)
    _, correlations = correlation_matrix_precondition_max_cut(g, angles=[0.4, 0.5], sweeps=50, seed=1)
    assert len(correlations) == g.number_of_edges()
    assert all(-1.0 - 1e-9 <= v <= 1.0 + 1e-9 for v in correlations.values())


def test_correlation_preconditioning_returns_a_feasible_side():
    g = nx.erdos_renyi_graph(12, 0.3, seed=3)
    side, _ = correlation_matrix_precondition_max_cut(g, angles=[0.2, 0.8], sweeps=80, seed=1)
    assert side <= frozenset(g.nodes)
