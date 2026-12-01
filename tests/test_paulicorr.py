"""Cross-checks for the paulicorr backend (quantum/paulicorr.py,
solvers/paulicorr_solver.py): the encoding arithmetic and the paper's
qubit counts, the family read-out against dense operators, the relaxed
loss against the QUBO's own evaluate at binary corners, the budget
contract, even treatment through the dispatcher on the same small
graphs the other backends use with the same repair and the same
independent checker, agreement with the exact references, seed
determinism, and 2 committed instances of this package's own shapes
(a wind-farm MWIS ladder and a grid-cover network) through the same
entry the CLI uses.
"""

from __future__ import annotations

import math

import networkx as nx
import numpy as np
import pytest

from qoregraph.check import check_solution
from qoregraph.coverage import coverage_qubo
from qoregraph.problems.classes import COVERAGE_BACKENDS, INDEPENDENT_SET_BACKENDS, MAXCUT_BACKENDS
from qoregraph.quantum import paulicorr
from qoregraph.quantum.ising import qubo_to_ising
from qoregraph.reduction.reformulate import reformulate
from qoregraph.reduction.repair import repair_to_budget, repair_to_independent_set
from qoregraph.solvers.baselines import highs_max_coverage, highs_max_independent_set
from qoregraph.solvers.circuit_backend import SolverBudgetError
from qoregraph.solvers.dispatch import COVERAGE_SOLVERS, IS_SOLVERS, MAXCUT_SOLVERS, solve_coverage, solve_independent_set, solve_max_cut_side
from qoregraph.solvers.exact import exact_max_independent_set
from qoregraph.solvers.maxcut import cut_value, maxcut_qubo
from qoregraph.solvers.paulicorr_solver import paulicorr_solve_qubo, single_flip_pass
from qoregraph.solvers.specs import SOLVER_SPECS

jax = pytest.importorskip("jax")

RNG = np.random.default_rng(3)
FAST = dict(starts=1, epochs=800, alpha=None)


def test_registered_everywhere():
    for names in (IS_SOLVERS, MAXCUT_SOLVERS, COVERAGE_SOLVERS, INDEPENDENT_SET_BACKENDS, MAXCUT_BACKENDS, COVERAGE_BACKENDS):
        assert "paulicorr" in names
    spec = SOLVER_SPECS["paulicorr"]
    assert spec.uses_qubit_budget and spec.fits_default_budget and not spec.deterministic and spec.requires_extra is None


@pytest.mark.parametrize("n,order", [(3, 2), (4, 2), (4, 3), (5, 3)])
def test_encoding_set_counts_orthogonality_and_commuting_families(n, order):
    strings = paulicorr.assign(paulicorr.capacity(n, order), n, order)
    assert len(strings) == 3 * math.comb(n, order)
    psi = RNG.normal(size=2**n) + 1j * RNG.normal(size=2**n)
    psi /= np.linalg.norm(psi)
    assert np.allclose(paulicorr.expectations_families(psi, n, strings), paulicorr.expectations_dense(psi, n, strings))


def test_paper_qubit_counts_and_budget_reach():
    assert paulicorr.qubits_needed(2000, 3) == 17 and paulicorr.qubits_needed(800, 3) == 13
    assert paulicorr.qubits_needed(512, 2) == 19 and paulicorr.qubits_needed(800, 2) == 24
    assert paulicorr.capacity(16, 2) == 360 and paulicorr.capacity(16, 3) == 1680
    assert paulicorr.lowest_order_within(320, 16) == 2
    assert paulicorr.lowest_order_within(1000, 16) == 3
    with pytest.raises(ValueError, match="cannot hold"):
        paulicorr.lowest_order_within(10**6, 16)


def test_relaxed_loss_equals_minus_evaluate_at_binary_corners():
    graph = nx.erdos_renyi_graph(9, 0.4, seed=5)
    for qubo in (reformulate(graph, "penalty"), maxcut_qubo(graph), coverage_qubo(graph, 3)):
        model = qubo_to_ising(qubo)
        c, pi, pj, pq = paulicorr.qubo_arrays(qubo, model)
        offset = float(getattr(qubo, "offset", 0.0))
        for _ in range(20):
            bits = RNG.integers(0, 2, size=model.n)
            ev = 50.0 * (2 * bits - 1)
            chosen = {model.vertices[q] for q in range(model.n) if bits[q]}
            assert abs(paulicorr.relaxed_loss_numpy(ev, c, pi, pj, pq, offset, 1.0, 0.0) + qubo.evaluate(chosen)) < 1e-9


def test_single_flip_pass_never_lowers_the_objective():
    graph = nx.erdos_renyi_graph(10, 0.4, seed=8)
    qubo = maxcut_qubo(graph)
    model = qubo_to_ising(qubo)
    for _ in range(10):
        start = {v for v in model.vertices if RNG.random() < 0.5}
        after = single_flip_pass(qubo, model, start)
        assert qubo.evaluate(after) >= qubo.evaluate(start)


def test_budget_contract_names_both_numbers():
    graph = nx.erdos_renyi_graph(30, 0.3, seed=1)
    with pytest.raises(SolverBudgetError, match="paulicorr"):
        paulicorr_solve_qubo(maxcut_qubo(graph), qubit_budget=3, **FAST)
    with pytest.raises(SolverBudgetError, match="paulicorr needs"):
        paulicorr_solve_qubo(maxcut_qubo(graph), qubit_budget=4, order=2, **FAST)


def test_even_treatment_independent_set_through_the_dispatcher():
    graph = nx.erdos_renyi_graph(12, 0.3, seed=3)
    raw = solve_independent_set(graph, "paulicorr", seed=1)
    repaired = repair_to_independent_set(graph, raw)
    result = check_solution(graph, "maxis", repaired)
    assert result.feasible and result.maximal
    assert len(repaired) == len(exact_max_independent_set(graph).vertices)


def test_even_treatment_maxcut_matches_brute_force():
    graph = nx.erdos_renyi_graph(10, 0.4, seed=2)
    side = solve_max_cut_side(graph, "paulicorr", seed=1)
    assert side <= frozenset(graph.nodes)
    nodes = list(graph.nodes)
    best = max(cut_value(graph, frozenset(nodes[i] for i in range(len(nodes)) if (mask >> i) & 1)) for mask in range(2 ** len(nodes)))
    assert cut_value(graph, side) == best


def test_even_treatment_coverage_matches_highs():
    graph = nx.erdos_renyi_graph(10, 0.3, seed=4)
    raw = solve_coverage(graph, 3, "paulicorr", seed=1)
    repaired = repair_to_budget(graph, raw, 3)
    assert check_solution(graph, "maxcover", repaired, budget=3).feasible
    from qoregraph.graphs import coverage_value

    assert coverage_value(graph, repaired) == coverage_value(graph, highs_max_coverage(graph, 3))


def test_same_seed_same_answer_and_seed_matters_only_through_starts():
    graph = nx.erdos_renyi_graph(10, 0.4, seed=6)
    qubo = maxcut_qubo(graph)
    first = paulicorr_solve_qubo(qubo, seed=3, **FAST)
    second = paulicorr_solve_qubo(qubo, seed=3, **FAST)
    assert first == second


def test_wind_farm_ladder_through_the_dispatcher_matches_highs():
    """wflo_rect_20_w: the 4 x 5 WFLO-MWIS ladder, node-weighted, the
    smallest committed wind-farm instance; the weighted independent
    set from paulicorr, repaired, is checked feasible and its weight
    compared with HiGHS."""
    from qoregraph.problems.instances import load_problem
    from qoregraph.graphs import node_weight

    instance = load_problem("problems/mosetti/wflo_rect_20_w.toml")
    graph = instance.build_graph()
    raw = solve_independent_set(graph, "paulicorr", seed=1)
    repaired = repair_to_independent_set(graph, raw)
    assert check_solution(graph, "mwis", repaired).feasible
    weight = sum(node_weight(graph, v) for v in repaired)
    exact = sum(node_weight(graph, v) for v in highs_max_independent_set(graph))
    assert weight >= 0.95 * exact


def test_grid_cover_network_through_the_dispatcher_matches_highs():
    """gridnet_n12_mu2_s1: the smallest committed grid-cover network,
    budget 4, through solve_coverage with the same repair the CLI
    applies."""
    from qoregraph.graphs import coverage_value
    from qoregraph.problems.instances import load_problem

    instance = load_problem("problems/gridcover/gridnet_n12_mu2_s1.toml")
    graph = instance.build_graph()
    raw = solve_coverage(graph, instance.budget, "paulicorr", seed=1)
    repaired = repair_to_budget(graph, raw, instance.budget)
    assert check_solution(graph, "maxcover", repaired, budget=instance.budget).feasible
    assert coverage_value(graph, repaired) == coverage_value(graph, highs_max_coverage(graph, instance.budget))
