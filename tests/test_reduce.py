"""Twin-check tests for kernelisation.

The master claim under test, for every rule and every combination of
rules: reduce the graph to its kernel, solve the kernel by direct
exhaustive search (the exact engine, an algorithm reduce.py shares no
code with), reconstruct an independent set on the original graph, and
confirm its size matches the exact engine's answer on the original,
unreduced graph. This is run on hand-built graphs chosen to isolate one
rule at a time, and then on many random graphs to catch a defect no
single hand-built case would expose.
"""

from __future__ import annotations

import pathlib
import random

import networkx as nx
import pytest

from qoregraph.solvers.exact import exact_max_independent_set
from qoregraph.graphs import is_independent_set, is_maximal_independent_set
from qoregraph.reduction.reduce import (
    _apply_degree2_fold_rule,
    _apply_domination_rule,
    _apply_high_degree_rule,
    _apply_triangle_inclusion_rule,
    _lp_relaxation_rule,
    reconstruct_independent_set,
    reduce_independent_set,
)


def _twin_check(graph: nx.Graph):
    """Shared assertion: reduce, exact-solve the kernel, reconstruct, compare to
    the exact answer on the original graph."""
    exact_original = exact_max_independent_set(graph)
    result = reduce_independent_set(graph)
    kernel_exact = exact_max_independent_set(result.kernel) if result.n_after_reduction > 0 else None
    kernel_solution = kernel_exact.vertices if kernel_exact else frozenset()
    reconstructed = reconstruct_independent_set(kernel_solution, result)
    assert is_independent_set(graph, reconstructed), "reconstruction is not independent"
    assert is_maximal_independent_set(graph, reconstructed), "reconstruction is not maximal"
    from qoregraph.graphs import total_node_weight

    reconstructed_weight = total_node_weight(graph, reconstructed)
    assert reconstructed_weight == pytest.approx(exact_original.value), (
        f"reduce+solve+reconstruct gives {reconstructed_weight}, "
        f"exact gives {exact_original.value}"
    )
    return result


# --- domination rule (subsumes isolated and unweighted pendant) --------------


def test_domination_rule_absorbs_isolated_vertices():
    g = nx.Graph()
    g.add_edge(0, 1)
    g.add_nodes_from([2, 3])  # isolated
    safe = set()
    fired = _apply_domination_rule(g, safe)
    assert fired
    assert {2, 3} <= safe
    assert 2 not in g and 3 not in g


def test_domination_rule_no_op_on_a_triangle():
    # Every vertex of a triangle has 2 neighbours of equal weight, so no
    # vertex dominates its neighbourhood: the rule must not fire.
    g = nx.complete_graph(3)
    safe = set()
    assert not _apply_domination_rule(g, safe)
    assert safe == set()


def test_domination_rule_on_single_pendant_unweighted():
    # 0 is pendant on 1; 1 also anchors a triangle {2, 3, 4} that
    # survives intact once 1 is gone, so this isolates exactly 1
    # firing rather than cascading further (a bare star's other leaves
    # would themselves go isolated and get swept up in the same call,
    # which is correct but does not isolate a single firing; see
    # test_domination_rule_chains for that fuller cascade instead).
    g = nx.Graph()
    g.add_edges_from([(0, 1), (1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)])
    safe = set()
    fired = _apply_domination_rule(g, safe)
    assert fired
    assert 0 in safe
    assert 0 not in g
    assert 1 not in g  # neighbour removed with it
    assert set(g.nodes) == {2, 3, 4}  # the triangle is not domination-eligible, survives intact


def test_domination_rule_chains():
    # 0 and 3 are both pendant from the start (0 on 1, 3 on 2). Once 0
    # removes 1, vertex 2 loses a neighbour and is exposed as pendant on
    # 3 in the same pass, so a path on an even vertex count is fully
    # resolved by the domination rule alone, in one call.
    g = nx.path_graph(4)  # 0-1-2-3
    safe = set()
    fired = _apply_domination_rule(g, safe)
    assert fired
    assert safe == {0, 2}
    assert set(g.nodes) == set()


def test_domination_rule_fires_on_a_high_degree_dominating_vertex():
    # A star with a heavy centre: the centre's weight (10) is at least
    # the total leaf weight (4 leaves at weight 2 each = 8), so the
    # centre, not any leaf, is the vertex the rule should include, even
    # though it has degree 4, well past a pendant's degree 1.
    g = nx.star_graph(4)  # centre 0, leaves 1..4
    nx.set_node_attributes(g, {0: 10.0, 1: 2.0, 2: 2.0, 3: 2.0, 4: 2.0}, "weight")
    safe = set()
    fired = _apply_domination_rule(g, safe)
    assert fired
    assert safe == {0}
    assert set(g.nodes) == set()  # leaves removed alongside the centre


def test_domination_rule_does_not_fire_when_weight_falls_short():
    # Centre weight 5 against a leaf total of 8: the rule must not fire
    # on the centre (and no leaf dominates its own single neighbour,
    # the centre, since 2 < 5 for each leaf individually either).
    g = nx.star_graph(4)
    nx.set_node_attributes(g, {0: 5.0, 1: 2.0, 2: 2.0, 3: 2.0, 4: 2.0}, "weight")
    safe = set()
    assert not _apply_domination_rule(g, safe)


def test_domination_rule_twin_check_isolated_and_path():
    g = nx.Graph()
    g.add_edges_from([(0, 1), (1, 2)])
    g.add_nodes_from([3, 4, 5])
    _twin_check(g)


def test_domination_rule_twin_check_on_path():
    _twin_check(nx.path_graph(7))


def test_domination_rule_twin_check_on_star():
    _twin_check(nx.star_graph(6))


@pytest.mark.parametrize("seed", range(30))
def test_domination_rule_matches_exact_mwis_random_weighted(seed):
    """The claim that matters for this rule: applying it to
    fixpoint (in isolation, no other rule), then solving the residual
    kernel exactly and reconstructing, matches the exact answer on the
    original weighted graph, on graphs dense and varied enough that
    some vertex dominates its neighbourhood only sometimes."""
    g = nx.erdos_renyi_graph(11, 0.3, seed=seed)
    weights = {v: 1.0 + ((v * 19 + seed * 7) % 13) for v in g.nodes}
    nx.set_node_attributes(g, weights, "weight")
    exact = exact_max_independent_set(g)

    kernel = g.copy()
    safe: set = set()
    changed = True
    while changed:
        changed = _apply_domination_rule(kernel, safe)
    kernel_exact = exact_max_independent_set(kernel) if kernel.number_of_nodes() > 0 else None
    kernel_solution = kernel_exact.vertices if kernel_exact else frozenset()

    from qoregraph.graphs import total_node_weight

    reconstructed = frozenset(kernel_solution) | safe
    assert is_independent_set(g, reconstructed)
    assert total_node_weight(g, reconstructed) == pytest.approx(exact.value)


# --- degree-2 fold rule -------------------------------------------------------


def test_fold_rule_on_explicit_cherry():
    # 0 has degree 2, neighbours 1 and 2, which are not adjacent.
    g = nx.Graph()
    g.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 4)])
    folds: list = []
    import itertools

    fired = _apply_degree2_fold_rule(g, folds, itertools.count())
    assert fired
    # This graph is path 3-1-0-2-4; folding may cascade to full absorption,
    # so only check the first-generation fold record shape here directly
    # on a graph too small to cascade: use a version with extra padding.


def test_fold_rule_no_cascade_case():
    # 1 and 2 each carry 2 external neighbours, so the merged vertex lands
    # at degree 4, not degree 2, and is not itself fold-eligible on the
    # next pass: exactly 1 fold, with no cascade behind it.
    g = nx.Graph()
    g.add_edges_from([(0, 1), (0, 2), (1, 3), (1, 30), (2, 4), (2, 40)])
    folds: list = []
    import itertools

    fired = _apply_degree2_fold_rule(g, folds, itertools.count())
    assert fired
    assert len(folds) == 1
    record = folds[0]
    assert record.center == 0
    assert set(record.pair) == {1, 2}
    assert record.merged_vertex in g
    assert set(g.neighbors(record.merged_vertex)) == {3, 30, 4, 40}
    assert 0 not in g and 1 not in g and 2 not in g


def test_fold_rule_skips_triangle():
    g = nx.Graph()
    g.add_edges_from([(0, 1), (0, 2), (1, 2), (1, 3)])  # 0's neighbours 1,2 ARE adjacent
    folds: list = []
    import itertools

    fired = _apply_degree2_fold_rule(g, folds, itertools.count())
    assert not fired
    assert 0 in g  # the triangle-inclusion rule's case, not this one; see below


def test_fold_rule_twin_check_on_cherry_path():
    _twin_check(nx.path_graph(5))  # exercises the cascading fold traced by hand


def test_fold_rule_twin_check_on_padded_cherry():
    g = nx.Graph()
    g.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (3, 6), (4, 5), (4, 6)])
    _twin_check(g)


def test_fold_rule_reconstruction_matches_exact_on_padded_cherry():
    g = nx.Graph()
    g.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (3, 6), (4, 5), (4, 6)])
    result = _twin_check(g)
    assert len(result.folds) >= 1  # confirms the fold path, not just the LP path, ran


# --- degree-2 triangle inclusion rule -----------------------------------------


def test_triangle_rule_includes_the_degree2_vertex():
    g = nx.Graph()
    g.add_edges_from([(0, 1), (0, 2), (1, 2), (1, 3)])  # 0 degree 2, neighbours 1,2 adjacent
    safe = set()
    fired = _apply_triangle_inclusion_rule(g, safe)
    assert fired
    assert 0 in safe
    assert 0 not in g and 1 not in g and 2 not in g
    assert set(g.nodes) == {3}  # 1's other neighbour survives, now isolated


def test_triangle_rule_skips_non_adjacent_neighbours():
    # 0 has degree 2, neighbours 1 and 2, NOT adjacent: the fold rule's
    # case, not this one.
    g = nx.Graph()
    g.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 4)])
    safe = set()
    fired = _apply_triangle_inclusion_rule(g, safe)
    assert not fired
    assert 0 in g


def test_triangle_rule_on_bare_triangle():
    g = nx.complete_graph(3)  # every vertex has degree 2, all neighbours adjacent
    safe = set()
    fired = _apply_triangle_inclusion_rule(g, safe)
    assert fired
    assert len(safe) == 1  # exactly 1 of the 3 is included; the whole triangle resolves at once
    assert g.number_of_nodes() == 0


def test_triangle_rule_twin_check_on_bare_triangle():
    _twin_check(nx.complete_graph(3))


def test_triangle_rule_twin_check_on_windmill():
    # Several triangles sharing 1 hub vertex: each blade's outer edge
    # is a triangle-inclusion case once the hub itself is resolved by
    # a different rule, or the blades resolve independently depending
    # on order; the twin check does not care which path the fixpoint
    # loop takes, only that the final answer is exact.
    g = nx.Graph()
    hub = 0
    for blade in range(4):
        a, b = 1 + 2 * blade, 2 + 2 * blade
        g.add_edges_from([(hub, a), (hub, b), (a, b)])
    _twin_check(g)


@pytest.mark.parametrize("seed", range(15))
def test_triangle_rule_matches_exact_combined_with_fold(seed):
    """Both degree-2 rules together (fold and triangle-inclusion, no
    domination or LP), on random graphs seeded to be triangle-dense
    enough that both rules are likely exercised."""
    g = nx.random_regular_graph(4, 14, seed=seed)
    # thin the graph down toward degree-2-eligible territory by removing
    # a deterministic subset of edges, keeping the seed reproducible
    rng = __import__("random").Random(seed)
    edges = list(g.edges)
    rng.shuffle(edges)
    g.remove_edges_from(edges[: len(edges) // 2])
    _twin_check(g)


# --- LP-relaxation rule -------------------------------------------------------


def test_lp_rule_fixes_cheaper_endpoint_into_cover():
    g = nx.Graph()
    g.add_edge("u", "v")
    nx.set_node_attributes(g, {"u": 1.0, "v": 5.0}, "weight")
    safe = set()
    fired = _lp_relaxation_rule(g, safe)
    assert fired
    assert safe == {"v"}  # the heavier endpoint is safely in the independent set
    assert "u" not in g  # the cheaper endpoint is safely in the cover, just removed
    assert "v" not in g


def test_lp_rule_no_op_on_graph_with_no_edges():
    g = nx.Graph()
    g.add_nodes_from([0, 1, 2])
    safe = set()
    assert not _lp_relaxation_rule(g, safe)


def test_lp_rule_leaves_odd_cycle_untouched():
    # The odd-cycle LP relaxation is the textbook all-half-integral case:
    # no vertex is fixed, so the rule must not fire and the kernel is the
    # whole cycle. This is the frustrated limit, which resists
    # reduction.
    g = nx.cycle_graph(5)
    nx.set_node_attributes(g, 1.0, "weight")  # force the weighted code path
    safe = set()
    fired = _lp_relaxation_rule(g, safe)
    assert not fired
    assert safe == set()
    assert g.number_of_nodes() == 5


def test_lp_rule_twin_check_weighted_triangle_plus_pendant():
    g = nx.Graph()
    g.add_edges_from([(0, 1), (1, 2), (0, 2), (2, 3)])
    nx.set_node_attributes(g, {0: 2.0, 1: 1.0, 2: 4.0, 3: 3.0}, "weight")
    _twin_check(g)


# --- high-degree rule (Buss and Goldsmith; upper bound per Angara et al.) ---


def test_high_degree_rule_no_op_on_a_triangle():
    """A triangle: greedy_independent_set (smallest-current-degree-first)
    picks any 1 vertex, leaving a complement upper bound of 2, and no
    vertex in a triangle has degree above 2, so the rule must not fire."""
    g = nx.complete_graph(3)
    working = g.copy()
    fired = _apply_high_degree_rule(working)
    assert fired is False
    assert working.number_of_nodes() == 3


def test_high_degree_rule_fires_on_a_star_and_removes_the_hub():
    """A star K_{1,5}: greedy_independent_set picks smallest-degree
    vertices first, so it picks all 5 degree-1 leaves before ever
    reaching the degree-5 hub, leaving budget = 6 - 5 = 1; the hub's
    degree of 5 exceeds that budget, so it is forced out, correctly:
    the true maximum independent set here is exactly the 5 leaves, with
    the hub excluded, matching what greedy already found on its own."""
    g = nx.star_graph(5)  # hub 0, leaves 1..5
    working = g.copy()
    fired = _apply_high_degree_rule(working)
    assert fired is True
    assert 0 not in working
    assert set(working.nodes) == {1, 2, 3, 4, 5}


def test_high_degree_rule_fires_and_excludes_the_forced_vertex():
    """2 disjoint triangles sharing no vertices, plus 1 extra vertex
    connected to every other vertex (degree 8, unmistakably higher than
    any budget a 9-vertex graph's greedy complement could leave room
    for): that hub vertex must be excluded from every maximum
    independent set (each triangle contributes at most 1 vertex, so the
    true optimum is well below what including the hub could ever
    allow), and the rule must remove it without adding it to any safe
    set (it is excluded, not included)."""
    g = nx.Graph()
    g.add_edges_from([(0, 1), (1, 2), (0, 2)])  # triangle 1
    g.add_edges_from([(3, 4), (4, 5), (3, 5)])  # triangle 2
    hub = "hub"
    for v in range(6):
        g.add_edge(hub, v)
    working = g.copy()
    fired = _apply_high_degree_rule(working)
    assert fired is True
    assert hub not in working


@pytest.mark.parametrize("seed", range(300))
def test_high_degree_rule_removed_vertices_are_never_in_the_exact_mis(seed):
    """The strongest available check, run on every one of 300 random
    graphs: whatever the rule removes,
    exact_max_independent_set on the ORIGINAL graph must never choose,
    confirming the specific claim the rule makes (this vertex is in
    every minimum vertex cover) rather than only the end-to-end value.
    """
    n = 4 + (seed % 15)
    p = 0.1 + 0.5 * ((seed * 37) % 100) / 100.0
    g = nx.erdos_renyi_graph(n, p, seed=seed)
    working = g.copy()
    if not _apply_high_degree_rule(working):
        return  # did not fire on this graph; nothing to check
    removed = set(g.nodes) - set(working.nodes)
    exact = exact_max_independent_set(g)
    assert not (removed & exact.vertices), (
        f"high-degree rule removed {removed}, but the exact MIS is "
        f"{exact.vertices}, which overlaps it"
    )


def test_high_degree_rule_on_empty_graph_is_a_no_op():
    g = nx.Graph()
    assert _apply_high_degree_rule(g) is False


def test_high_degree_rule_within_the_full_pipeline_on_chesapeake():
    """The concrete, real-instance case this rule was added for: the
    real QOBLIB chesapeake graph (39 vertices) was reduction-resistant
    (n_after_reduction = 39, fraction_removed = 0) under the 4 rules that
    existed before this one; with the high-degree rule active it now
    resolves completely. Pinned here as the regression this rule must
    not lose, with the isolated before/after comparison that established
    it kept alongside in docs/notes.md."""
    from qoregraph.problems.loaders import load_dimacs_graph

    path = pathlib.Path(__file__).resolve().parents[1] / "problems" / "qoblib" / "chesapeake.gph"
    g = load_dimacs_graph(path)
    result = reduce_independent_set(g)
    assert result.n_after_reduction == 0
    assert result.fraction_removed == 1.0


# --- the combined pipeline, randomised -----------------------------------


@pytest.mark.parametrize("seed", range(20))
def test_reduce_twin_check_random_unweighted(seed):
    g = nx.erdos_renyi_graph(14, 0.25, seed=seed)
    _twin_check(g)


@pytest.mark.parametrize("seed", range(10))
def test_reduce_twin_check_random_regular(seed):
    g = nx.random_regular_graph(3, 16, seed=seed)
    _twin_check(g)


@pytest.mark.parametrize("seed", range(15))
def test_reduce_twin_check_random_weighted(seed):
    g = nx.erdos_renyi_graph(12, 0.3, seed=seed)
    weights = {v: 1.0 + ((v * 37 + seed * 13) % 11) for v in g.nodes}
    nx.set_node_attributes(g, weights, "weight")
    _twin_check(g)


def test_reduction_fraction_is_one_when_kernel_empty():
    g = nx.path_graph(6)  # fully resolved by domination chaining
    result = reduce_independent_set(g)
    assert result.n_after_reduction == 0
    assert result.fraction_removed == 1.0


def test_reduction_fraction_zero_on_empty_graph():
    g = nx.Graph()
    result = reduce_independent_set(g)
    assert result.n_before_reduction == 0
    assert result.fraction_removed == 0.0


def test_reduce_does_not_mutate_input_graph():
    g = nx.path_graph(5)
    edges_before = set(g.edges)
    reduce_independent_set(g)
    assert set(g.edges) == edges_before
    assert g.number_of_nodes() == 5


def test_weighted_graph_skips_fold_and_triangle_rules_but_not_domination():
    # A path, weighted uniformly: domination still applies (it is
    # weight-safe throughout) and resolves this instance completely by
    # itself; fold specifically is what is restricted to unweighted
    # graphs, confirmed here by checking no FoldRecord is ever produced.
    g = nx.path_graph(9)
    nx.set_node_attributes(g, 1.0, "weight")
    result = reduce_independent_set(g)
    assert result.folds == []
    assert result.n_after_reduction == 0  # domination alone fully resolves a weighted path


def test_dense_frustrated_instance_resists_reduction():
    # An odd cycle resists every rule here: every vertex has exactly 2
    # neighbours of equal weight, so domination never fires (weight 1
    # does not dominate a neighbour total of 2); no pendant exists to
    # trigger degree-2 rules either way, and those are unweighted-only
    # regardless; the dedicated LP test above already shows the odd
    # cycle is the textbook all-half-integral no-op case.
    g = nx.cycle_graph(7)
    nx.set_node_attributes(g, 1.0, "weight")
    result = reduce_independent_set(g)
    assert result.n_after_reduction == 7
    assert result.fraction_removed == 0.0


# --- neighbourhood dominance (N[u] inside N[v], w(u) >= w(v): remove v) ---


@pytest.mark.parametrize("seed", range(40))
def test_neighbourhood_dominance_keeps_the_weighted_optimum(seed):
    """The rule alone, then the whole reduce stage, against the exact
    reference on random weighted graphs, four weight laws in turn."""
    from qoregraph.reduction.reduce import _apply_neighbourhood_dominance_rule

    rng = random.Random(seed)
    g = nx.gnp_random_graph(rng.randint(5, 12), rng.choice([0.25, 0.4, 0.6]), seed=seed)
    for v in g.nodes:
        g.nodes[v]["weight"] = [1.0, float(rng.randint(1, 4)), rng.uniform(0.1, 10.0), rng.expovariate(1.0)][seed % 4]
    optimum = exact_max_independent_set(g).value
    reduced = g.copy()
    _apply_neighbourhood_dominance_rule(reduced)
    assert exact_max_independent_set(reduced).value == pytest.approx(optimum)
    result = reduce_independent_set(g)
    kernel_choice = exact_max_independent_set(result.kernel).vertices if result.kernel.number_of_nodes() else frozenset()
    chosen = reconstruct_independent_set(kernel_choice, result)
    assert all(not g.has_edge(a, b) for a in chosen for b in chosen if a != b)
    assert sum(g.nodes[v]["weight"] for v in chosen) == pytest.approx(optimum)


def test_neighbourhood_dominance_removes_the_dominated_vertex_not_the_dominating_one():
    """On a pendant edge u - v - x, N[u] = {u, v} lies inside N[v]; with
    w(u) = w(v) the rule removes v, and u survives."""
    from qoregraph.reduction.reduce import _apply_neighbourhood_dominance_rule

    g = nx.path_graph(3)
    for v in g.nodes:
        g.nodes[v]["weight"] = 1.0
    _apply_neighbourhood_dominance_rule(g)
    assert 1 not in g and 0 in g
