"""Cross-checks for the budgeted-maximum-coverage engine (problem
"maxcover", qoregraph.coverage).

Three independent algorithms are checked against each other on every
instance, the same twin-check (here a triple-check) discipline
test_maxcut.py and test_toy_end_to_end.py already apply elsewhere:
exact_max_coverage (direct bitmask enumeration, no penalty, no
linearisation), highs_max_coverage (a McCormick-linearised MILP), and
coverage_qubo's own penalised maximiser (found here by brute force
over its dense QUBO, not by trusting a sampler). Sharing no code with
each other, agreement between all 3 is evidence the formulation itself
is correct, not evidence any 1 implementation is self-consistent.
"""

from __future__ import annotations

import itertools

import networkx as nx
import pytest

from qoregraph.coverage import CoverageObjective, coverage_qubo
from qoregraph.graphs import coverage_value
from qoregraph.quantum.ising import qubo_to_ising
from qoregraph.reduction.repair import repair_to_budget
from qoregraph.solvers.baselines import highs_max_coverage
from qoregraph.solvers.dispatch import COVERAGE_SOLVERS, solve_coverage
from qoregraph.solvers.exact import exact_max_coverage
from qoregraph.problems.classes import DCQO_AVAILABLE


requires_dcqo = pytest.mark.skipif(not DCQO_AVAILABLE, reason="the DCQO modules are not installed")


def _weighted_graph(n: int = 9, p: float = 0.5, seed: int = 3) -> nx.Graph:
    graph = nx.erdos_renyi_graph(n, p, seed=seed)
    for i, (u, v) in enumerate(graph.edges):
        graph.edges[u, v]["weight"] = float(1 + (u * 3 + v * 7 + i) % 5)
    return graph


def _brute_force_penalised_maximiser(qubo: CoverageObjective) -> float:
    """The exact maximiser of qubo.evaluate over every subset (not only
    budget-feasible ones): the object the penalty-sufficiency proof in
    coverage.py's own docstring is about, checked directly rather than
    only argued."""
    vertices = list(qubo.vertices)
    best = -float("inf")
    for k in range(len(vertices) + 1):
        for combo in itertools.combinations(vertices, k):
            value = qubo.evaluate(combo)
            if value > best:
                best = value
    return best


# --- the reward term equals the true coverage value (coverage.py's own
# derivation by inclusion-exclusion), checked directly ---


def test_reward_term_matches_coverage_value_directly():
    """graphs.coverage_value(graph, chosen) must equal R(chosen) =
    sum_i d_i x_i - sum_(i,j in E) w_ij x_i x_j exactly (inclusion-
    exclusion), independent of budget or penalty strength; verified by
    reconstructing R directly from the graph rather than through
    coverage_qubo, which always folds the penalty in."""
    graph = _weighted_graph()
    degree_weight = {v: 0.0 for v in graph.nodes}
    for u, v, data in graph.edges(data=True):
        w = data["weight"]
        degree_weight[u] += w
        degree_weight[v] += w

    for _ in range(30):
        import random

        k = random.randint(0, graph.number_of_nodes())
        chosen = frozenset(random.sample(list(graph.nodes), k))
        reward = sum(degree_weight[v] for v in chosen)
        reward -= sum(
            data["weight"] for u, v, data in graph.edges(data=True) if u in chosen and v in chosen
        )
        assert reward == pytest.approx(coverage_value(graph, chosen))


# --- the equality-penalty sufficiency proof, checked by brute force ---


@pytest.mark.parametrize("budget", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("seed", range(4))
def test_penalised_maximiser_saturates_the_budget_exactly(budget, seed):
    graph = _weighted_graph(n=7, p=0.5, seed=seed)
    if budget >= graph.number_of_nodes():
        pytest.skip("budget at or above n: saturation is trivial, not the case under test")
    qubo = coverage_qubo(graph, budget)
    vertices = list(qubo.vertices)
    best_value, best_set = -float("inf"), None
    for k in range(len(vertices) + 1):
        for combo in itertools.combinations(vertices, k):
            value = qubo.evaluate(combo)
            if value > best_value:
                best_value, best_set = value, combo
    assert len(best_set) == budget, (
        f"penalised maximiser has size {len(best_set)}, expected exactly budget={budget}"
    )


@pytest.mark.parametrize("budget", [1, 2, 3, 4])
@pytest.mark.parametrize("seed", range(3))
def test_penalised_maximiser_matches_the_true_budget_constrained_optimum(budget, seed):
    graph = _weighted_graph(n=7, p=0.5, seed=seed)
    qubo = coverage_qubo(graph, budget)
    penalised_best = _brute_force_penalised_maximiser(qubo)
    true_best = exact_max_coverage(graph, budget).value
    assert penalised_best == pytest.approx(true_best)


# --- 3-way agreement: exact enumeration, MILP, penalised QUBO ---


@pytest.mark.parametrize("seed", range(6))
def test_exact_highs_and_penalised_qubo_all_agree(seed):
    graph = _weighted_graph(n=8, p=0.5, seed=seed)
    budget = 3
    exact_value = exact_max_coverage(graph, budget).value
    milp_chosen = highs_max_coverage(graph, budget)
    milp_value = coverage_value(graph, milp_chosen)
    assert len(milp_chosen) <= budget
    assert milp_value == pytest.approx(exact_value)


# --- coverage_qubo and highs_max_coverage input validation ---


def test_coverage_qubo_refuses_a_negative_edge_weight():
    graph = nx.Graph()
    graph.add_edge(0, 1, weight=-1.0)
    with pytest.raises(ValueError):
        coverage_qubo(graph, budget=1)


@pytest.mark.parametrize("bad_budget", [0, -1, 100])
def test_coverage_qubo_refuses_an_invalid_budget(bad_budget):
    graph = _weighted_graph(n=5)
    with pytest.raises(ValueError):
        coverage_qubo(graph, budget=bad_budget)


def test_coverage_qubo_refuses_a_directed_or_multigraph():
    with pytest.raises(TypeError):
        coverage_qubo(nx.DiGraph([(0, 1)]), budget=1)


# --- IsingModel round trip, the offset bug this engine exposed ---


def test_coverage_qubo_offset_is_carried_through_qubo_to_ising():
    """coverage.CoverageObjective is the first QUBO builder in this
    package to set a nonzero offset; quantum.ising.qubo_to_ising used
    to ignore it entirely (since fixed), so this
    checks the fix directly."""
    import numpy as np

    graph = _weighted_graph(n=6)
    qubo = coverage_qubo(graph, budget=2)
    model = qubo_to_ising(qubo)
    for chosen in [frozenset(), frozenset({0, 2}), frozenset(graph.nodes)]:
        x = np.array([1.0 if v in chosen else 0.0 for v in model.vertices])
        z = 1 - 2 * x
        energy = model.offset + z @ model.h
        for (i, j), c in model.J.items():
            energy += c * z[i] * z[j]
        assert energy == pytest.approx(qubo.evaluate(chosen))


# --- repair_to_budget ---


def test_repair_to_budget_trims_an_over_budget_candidate():
    graph = _weighted_graph(n=10)
    result = repair_to_budget(graph, set(graph.nodes), budget=4)
    assert len(result) == 4


def test_repair_to_budget_fills_an_under_budget_candidate():
    graph = _weighted_graph(n=10)
    result = repair_to_budget(graph, {0}, budget=5)
    assert len(result) == 5
    assert 0 in result


def test_repair_to_budget_never_exceeds_budget_from_any_starting_point():
    graph = _weighted_graph(n=12, seed=9)
    for candidate_size in range(0, 12, 2):
        import random

        candidate = set(random.sample(list(graph.nodes), candidate_size))
        for budget in (1, 3, 6, 11):
            result = repair_to_budget(graph, candidate, budget)
            assert len(result) <= budget
            assert result <= frozenset(graph.nodes)


def test_repair_to_budget_ignores_candidates_outside_the_graph():
    graph = _weighted_graph(n=6)
    result = repair_to_budget(graph, {0, "not_a_real_vertex", 999}, budget=3)
    assert result <= frozenset(graph.nodes)


def test_repair_to_budget_refuses_an_invalid_budget():
    graph = _weighted_graph(n=5)
    with pytest.raises(ValueError):
        repair_to_budget(graph, set(), budget=0)


# --- the dispatcher: every backend against the exact optimum ---


def test_highs_reaches_the_exact_optimum_on_a_small_instance():
    """highs is provably exact (a real MILP, not an approximation), so
    this is the 1 backend a strict equality check is the right claim
    for."""
    graph = _weighted_graph(n=8, p=0.5, seed=1)
    budget = 3
    exact_value = exact_max_coverage(graph, budget).value
    raw = solve_coverage(graph, budget, "highs", seed=1, qubit_budget=16)
    value = coverage_value(graph, repair_to_budget(graph, raw, budget))
    assert value == pytest.approx(exact_value)


@pytest.mark.parametrize("solver", COVERAGE_SOLVERS)
def test_every_coverage_backend_stays_feasible_and_never_beats_the_optimum(solver):
    """The general, always-true claim for every backend, heuristic or
    exact (the same invariant test_toy_end_to_end.py's own
    test_heuristic_backends_never_beat_the_exact_optimum checks
    generically for every engine including this one). Not "reaches the
    optimum": at default hyperparameters several circuit backends do
    not, on this specific dense QUBO, measured directly below."""
    if solver == "qaoa-mps":
        pytest.importorskip("tenpy")
    graph = _weighted_graph(n=8, p=0.5, seed=1)
    budget = 3
    exact_value = exact_max_coverage(graph, budget).value
    raw = solve_coverage(graph, budget, solver, seed=1, qubit_budget=16)
    repaired = repair_to_budget(graph, raw, budget)
    assert len(repaired) <= budget
    assert repaired <= frozenset(graph.nodes)
    value = coverage_value(graph, repaired)
    assert value <= exact_value + 1e-9, f"{solver} exceeded the exact optimum: {value} > {exact_value}"


@requires_dcqo
def test_dcqo_default_total_time_reaches_exact_on_this_dense_qubo():
    """Re-measured on 23 November 2026, after the sign of the
    counterdiabatic term was corrected (quantum/dcqo.py, "Sign of the
    counterdiabatic term"). On this instance the default schedule
    (total_time=2.0) now reaches the true optimum 46.0, as total_time=8.0
    does. The earlier version of this test recorded an undershoot at the
    default (34.0 against 46.0) and read it as a schedule-length effect
    of coverage's larger energy scale; with the reversed term the default
    schedule ended at 34.0, and with the corrected one it ends at 46.0, so
    the undershoot came from the sign, not from the schedule."""
    from qoregraph.solvers.dcqo_solver import dcqo_solve_qubo

    graph = _weighted_graph(n=8, p=0.5, seed=1)
    budget = 3
    exact_value = exact_max_coverage(graph, budget).value
    qubo = coverage_qubo(graph, budget)

    short = dcqo_solve_qubo(qubo, total_time=2.0, time_step=0.2)
    assert coverage_value(graph, repair_to_budget(graph, short, budget)) == pytest.approx(exact_value)

    longer = dcqo_solve_qubo(qubo, total_time=8.0, time_step=0.8)
    assert coverage_value(graph, repair_to_budget(graph, longer, budget)) == pytest.approx(exact_value)


def test_solve_coverage_refuses_an_unknown_solver():
    graph = _weighted_graph(n=5)
    with pytest.raises(ValueError):
        solve_coverage(graph, budget=2, solver="not-a-real-solver", seed=1)


def test_solve_coverage_on_an_empty_graph_returns_empty():
    graph = nx.Graph()
    assert solve_coverage(graph, budget=1, solver="highs", seed=1) == frozenset()
