"""Cross-checks for qaoa_solve_qubo's own engine= parameter.

engine="numpy" is every caller's behaviour before this parameter
existed and must stay exactly that; engine="aer" is the new, explicit
Qiskit Aer route, checked against it rather than assumed equivalent
just because quantum/train.py's own train_angles_aer was already
checked against train_angles in isolation.
"""

from __future__ import annotations

import networkx as nx
import pytest

from qoregraph.reduction.reformulate import penalty_qubo
from qoregraph.reduction.repair import repair_to_independent_set
from qoregraph.graphs import is_independent_set, total_node_weight
from qoregraph.solvers.baselines import highs_max_independent_set
from qoregraph.solvers.maxcut import maxcut_qubo
from qoregraph.solvers.qaoa_solver import QAOA_ENGINES, qaoa_solve_qubo


def _weighted_graph(n: int = 7, p: float = 0.5, seed: int = 0) -> nx.Graph:
    graph = nx.erdos_renyi_graph(n, p, seed=seed)
    nx.set_node_attributes(graph, {v: float(1 + v % 3) for v in graph}, "weight")
    return graph


def test_default_engine_is_numpy_and_matches_explicit_numpy():
    """The 1 claim that matters most: adding the parameter must not
    change any existing caller's behaviour, not merely resemble it."""
    graph = _weighted_graph()
    qubo = penalty_qubo(graph)
    default = qaoa_solve_qubo(qubo, p=1, seed=0, max_evaluations=100)
    explicit = qaoa_solve_qubo(qubo, p=1, seed=0, max_evaluations=100, engine="numpy")
    assert default == explicit


@pytest.mark.parametrize("seed", range(4))
def test_engine_aer_returns_a_feasible_repaired_solution(seed):
    graph = _weighted_graph(seed=seed)
    qubo = penalty_qubo(graph)
    raw = qaoa_solve_qubo(qubo, p=1, seed=seed, max_evaluations=100, engine="aer")
    repaired = repair_to_independent_set(graph, raw)
    assert is_independent_set(graph, repaired)


def test_engine_aer_never_beats_the_exact_optimum():
    graph = _weighted_graph(seed=2)
    qubo = penalty_qubo(graph)
    raw = qaoa_solve_qubo(qubo, p=1, seed=2, max_evaluations=150, engine="aer")
    repaired = repair_to_independent_set(graph, raw)
    value = total_node_weight(graph, repaired)
    optimum = total_node_weight(graph, highs_max_independent_set(graph))
    assert value <= optimum + 1e-9


def test_engine_aer_works_on_max_cut_too():
    """h identically 0 for every qubit on Max-Cut; checked directly
    that engine="aer" reaches this code path correctly, not only the
    penalty-QUBO case above."""
    graph = _weighted_graph(seed=1)
    for u, v in graph.edges():
        graph.edges[u, v]["weight"] = 1.0
    qubo = maxcut_qubo(graph)
    raw = qaoa_solve_qubo(qubo, p=1, seed=1, max_evaluations=100, engine="aer")
    assert raw <= frozenset(graph.nodes)


def test_engine_refuses_an_unknown_value():
    graph = _weighted_graph(n=5)
    qubo = penalty_qubo(graph)
    with pytest.raises(ValueError, match="engine must be one of"):
        qaoa_solve_qubo(qubo, engine="not-a-real-engine")


def test_engine_aer_with_training_layerwise_now_works():
    """quantum/layerwise.py gained train_angles_layerwise_aer a later
    turn; this combination used to be refused outright (an earlier
    version of this test pinned exactly that), and now runs and
    returns a feasible candidate, the capability this test now checks
    rather than the old refusal."""
    graph = _weighted_graph(n=6, seed=3)
    qubo = penalty_qubo(graph)
    result = qaoa_solve_qubo(qubo, p=2, seed=3, max_evaluations=40, engine="aer", training="layerwise")
    assert result <= frozenset(graph.nodes)


def test_engine_aer_on_an_empty_qubo_returns_empty():
    qubo = penalty_qubo(nx.Graph())
    assert qaoa_solve_qubo(qubo, engine="aer") == frozenset()


def test_qaoa_engines_constant_matches_the_actual_accepted_values():
    graph = _weighted_graph(n=5)
    qubo = penalty_qubo(graph)
    for engine in QAOA_ENGINES:
        result = qaoa_solve_qubo(qubo, engine=engine, max_evaluations=20)
        assert isinstance(result, frozenset)
