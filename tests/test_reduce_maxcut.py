"""Tests for qoregraph.reduction.reduce_maxcut: Rules 1 and 2 (Ferizovic,
Hespe, Lamm, Mnich, Schulz, and Strash, arXiv:1905.10902), cross-checked
against exhaustive enumeration and against the package's own exact
engine, never trusted from the derivation alone.
"""

from __future__ import annotations

import itertools

import networkx as nx
import pytest

from qoregraph.graphs import cut_value
from qoregraph.reduction.reduce_maxcut import reconstruct_max_cut_side, reduce_max_cut
from qoregraph.solvers.exact import MAX_EXACT_N, exact_max_cut


def _brute_force_max_cut(graph: nx.Graph):
    nodes = list(graph.nodes())
    n = len(nodes)
    if n == 0:
        return frozenset(), 0.0
    best_val, best_side = -1.0, frozenset()
    for mask in range(1 << n):
        side = frozenset(nodes[i] for i in range(n) if (mask >> i) & 1)
        val = cut_value(graph, side)
        if val > best_val:
            best_val, best_side = val, side
    return best_side, best_val


def _check(graph: nx.Graph):
    """1 shared assertion: the reduction's own claimed value and the
    reconstructed side's own directly measured value both match the
    graph's true optimum, computed independently by brute force."""
    result = reduce_max_cut(graph)
    kernel_side, kernel_opt = _brute_force_max_cut(result.kernel)
    reconstructed = reconstruct_max_cut_side(kernel_side, result)
    reconstructed_val = cut_value(graph, reconstructed)
    claimed_val = kernel_opt + result.contribution
    _, true_opt = _brute_force_max_cut(graph)
    assert claimed_val == pytest.approx(true_opt)
    assert reconstructed_val == pytest.approx(true_opt)
    return result


# --- structured cases, each exercising 1 named special case of Rule 1 or Rule 2 ---


def test_isolated_vertex_removed_at_0_contribution():
    g = nx.Graph()
    g.add_node(0)
    result = _check(g)
    assert result.n_after_reduction == 0
    assert result.contribution == 0.0


def test_isolated_edge_removed_at_contribution_1():
    g = nx.Graph()
    g.add_edge(0, 1)
    result = _check(g)
    assert result.n_after_reduction == 0
    assert result.contribution == 1.0


def test_pendant_vertex_removed_leaving_its_neighbour_external():
    g = nx.star_graph(4)  # hub 0, leaves 1..4, every leaf a pendant of the hub
    result = _check(g)
    assert result.n_after_reduction == 0


def test_complete_graph_reduces_entirely_via_rule_1():
    for n in (3, 4, 5, 6):
        g = nx.complete_graph(n)
        result = _check(g)
        assert result.n_after_reduction == 0
        assert result.contribution == (n // 2) * ((n + 1) // 2)


def test_induced_4_path_compresses_via_rule_2():
    g = nx.path_graph(4)  # 0-1-2-3, an induced path
    result = _check(g)
    assert result.contribution >= 2.0  # Rule 2 fires at least once


def test_overlapping_cliques_do_not_double_count_the_shared_edge():
    """K4 minus 1 edge: the counterexample that caught the missing
    external-external edge removal (the theorem's own G' subtracts
    all of E(G[S]), not only the edges touching an internal vertex)."""
    g = nx.Graph()
    g.add_edges_from([(0, 1), (0, 2), (0, 3), (1, 2), (2, 3)])
    result = _check(g)
    assert result.n_after_reduction == 0


def test_weighted_graph_bypasses_reduction_entirely():
    g = nx.erdos_renyi_graph(10, 0.4, seed=5)
    nx.set_edge_attributes(g, {e: 2.0 for e in g.edges()}, "weight")
    result = reduce_max_cut(g)
    assert result.n_after_reduction == g.number_of_nodes()
    assert result.contribution == 0.0
    assert result.operations == []


def test_reduce_does_not_mutate_the_input_graph():
    g = nx.complete_graph(4)
    edges_before = set(g.edges())
    reduce_max_cut(g)
    assert set(g.edges()) == edges_before
    assert g.number_of_nodes() == 4


# --- exhaustive brute-force battery over small random graphs ---


@pytest.mark.parametrize("seed", range(40))
def test_random_small_graphs_match_brute_force_optimum(seed):
    n = 1 + (seed % 9)
    p = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9][seed % 9]
    g = nx.erdos_renyi_graph(n, p, seed=seed)
    _check(g)


@pytest.mark.parametrize("seed", range(6))
def test_random_regular_graphs_match_brute_force_optimum(seed):
    n, d = (8, 3) if seed % 2 == 0 else (10, 2)
    g = nx.random_regular_graph(d, n, seed=seed)
    _check(g)


# --- moderate sizes against the package's own exact engine ---


@pytest.mark.parametrize("seed", range(5))
def test_moderate_graphs_match_the_exact_engine(seed):
    n = 12
    p = [0.1, 0.3, 0.5, 0.7, 0.9][seed]
    g = nx.erdos_renyi_graph(n, p, seed=seed)
    result = reduce_max_cut(g)
    assert result.n_after_reduction <= MAX_EXACT_N
    kernel_side, kernel_opt = exact_max_cut(result.kernel)
    reconstructed = reconstruct_max_cut_side(kernel_side, result)
    reconstructed_val = cut_value(g, reconstructed)
    _, true_opt = exact_max_cut(g)
    assert kernel_opt + result.contribution == pytest.approx(true_opt)
    assert reconstructed_val == pytest.approx(true_opt)


# --- reduction fraction, a sanity floor rather than an exact pin ---


def test_sparse_random_graphs_reduce_by_a_measurable_fraction():
    fractions = []
    for seed in range(20):
        g = nx.erdos_renyi_graph(30, 0.08, seed=seed)
        fractions.append(reduce_max_cut(g).fraction_removed)
    assert sum(fractions) / len(fractions) > 0.0, "sparse random graphs should reduce measurably"
