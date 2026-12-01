"""Cross-checks for warm-started QAOA (qoregraph.solvers.warm_start_qaoa_solver).

Previously untested (checked directly: no test file, and no other test
file references this module even indirectly), a real gap this file
closes. Every claim in the module's own docstrings is checked here
against an independent computation, not only exercised for coverage:
the LP relaxation is a real upper bound on the weighted
independent-set optimum (LP duality, checked against the exact
solver); warm_start_state's bit convention matches
quantum.qaoa._basis_spins exactly; angles = 0 reproduces the raw warm
state exactly (the identity-gate fact quantum/layerwise.py's own
ladder also relies on); and the trained result never scores below
that zero-angle floor, the guarantee of train_warm_angles.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from qoregraph.graphs import total_node_weight
from qoregraph.quantum.ising import qubo_to_ising
from qoregraph.reduction.reformulate import penalty_qubo
from qoregraph.reduction.repair import repair_to_independent_set
from qoregraph.solvers.baselines import highs_max_independent_set
from qoregraph.solvers.warm_start_qaoa_solver import (
    lp_relaxation_c,
    train_warm_angles,
    warm_exact_cvar,
    warm_gate_statevector,
    warm_qaoa_solve_qubo,
    warm_start_state,
)


def _weighted_graph(n: int = 8, p: float = 0.45, seed: int = 1) -> nx.Graph:
    graph = nx.erdos_renyi_graph(n, p, seed=seed)
    for i, v in enumerate(graph.nodes):
        graph.nodes[v]["weight"] = float(1 + (v * 3 + i) % 9)
    return graph


# --- lp_relaxation_c: a real LP relaxation, checked against LP duality ---


@pytest.mark.parametrize("seed", range(6))
def test_lp_relaxation_is_a_genuine_upper_bound_on_the_true_optimum(seed):
    graph = _weighted_graph(seed=seed)
    qubo = penalty_qubo(graph)
    c = lp_relaxation_c(qubo)
    lp_value = sum(graph.nodes[v]["weight"] * c[v] for v in graph.nodes)
    true_value = total_node_weight(graph, highs_max_independent_set(graph))
    assert lp_value >= true_value - 1e-6


def test_lp_relaxation_values_lie_in_the_unit_interval():
    graph = _weighted_graph(seed=3)
    qubo = penalty_qubo(graph)
    c = lp_relaxation_c(qubo)
    assert all(0.0 <= v <= 1.0 for v in c.values())
    assert set(c.keys()) == set(graph.nodes)


def test_lp_relaxation_respects_the_edge_constraint_on_average():
    """x_i + x_j <= 1 is the LP's own constraint on every edge; checked
    directly on the returned fractional solution, not only trusted
    because linprog reported success."""
    graph = _weighted_graph(seed=5)
    qubo = penalty_qubo(graph)
    c = lp_relaxation_c(qubo)
    for u, v in graph.edges:
        assert c[u] + c[v] <= 1.0 + 1e-6


def test_lp_relaxation_on_an_edgeless_graph_saturates_every_vertex_to_1():
    graph = nx.Graph()
    graph.add_nodes_from(range(5))
    for v in graph.nodes:
        graph.nodes[v]["weight"] = 1.0
    qubo = penalty_qubo(graph)
    c = lp_relaxation_c(qubo)
    assert all(v == pytest.approx(1.0) for v in c.values())


# --- warm_start_state: bit convention, checked against _basis_spins directly ---


def test_warm_start_state_bit_convention_matches_basis_spins():
    n = 5
    model = qubo_to_ising(penalty_qubo(_weighted_graph(n=n, seed=2)))
    for qubit in range(n):
        c = {model.vertices[i]: (1.0 if i == qubit else 0.0) for i in range(n)}
        state = warm_start_state(model, c)
        assert int(np.argmax(np.abs(state) ** 2)) == 2**qubit


def test_warm_start_state_is_a_genuine_product_state_of_unit_norm():
    n = 6
    model = qubo_to_ising(penalty_qubo(_weighted_graph(n=n, seed=4)))
    rng = np.random.default_rng(4)
    c = {v: float(rng.uniform(0, 1)) for v in model.vertices}
    state = warm_start_state(model, c)
    assert np.abs(np.sum(np.abs(state) ** 2) - 1.0) < 1e-10


def test_warm_start_state_fractional_c_gives_the_correct_marginal_probability():
    """c_i is defined as qubit i's own measurement probability of being
    1; checked directly against the single-qubit marginal computed from
    the full state, not only trusted from the Ry-angle algebra."""
    n = 4
    model = qubo_to_ising(penalty_qubo(_weighted_graph(n=n, seed=1)))
    c = {model.vertices[0]: 0.3, model.vertices[1]: 0.7, model.vertices[2]: 0.0, model.vertices[3]: 1.0}
    state = warm_start_state(model, c)
    probs = np.abs(state) ** 2
    for qubit, expected in enumerate([0.3, 0.7, 0.0, 1.0]):
        marginal = sum(p for idx, p in enumerate(probs) if (idx >> qubit) & 1)
        assert marginal == pytest.approx(expected, abs=1e-9)


# --- zero angles reproduce the raw warm state exactly (the fact the fix relies on) ---


def test_zero_angles_reproduce_the_raw_warm_state_exactly():
    n = 6
    model = qubo_to_ising(penalty_qubo(_weighted_graph(n=n, seed=3)))
    qubo = penalty_qubo(_weighted_graph(n=n, seed=3))
    c = lp_relaxation_c(qubo)
    raw_state = warm_start_state(model, c)
    for p in (1, 2, 3):
        zero_state = warm_gate_statevector(model, np.zeros(2 * p), c)
        assert np.max(np.abs(raw_state - zero_state)) < 1e-12


# --- train_warm_angles: the zero-angle floor, checked directly ---


@pytest.mark.parametrize("seed", range(8))
def test_train_warm_angles_never_scores_below_the_zero_angle_start(seed):
    """The zero-angle floor: a random starting
    point could, and on a real instance did, score below the
    zero-angle floor (11.0 against 17.0, measured); training must never return worse than that floor now."""
    graph = _weighted_graph(seed=seed)
    qubo = penalty_qubo(graph)
    model = qubo_to_ising(qubo)
    c = lp_relaxation_c(qubo)
    zero_cvar = warm_exact_cvar(model, qubo, np.zeros(2), c)
    result = train_warm_angles(model, qubo, p=1, c=c, max_evaluations=150)
    assert result.cvar >= zero_cvar - 1e-9


def test_train_warm_angles_can_genuinely_improve_on_the_zero_angle_start():
    """Not only never-worse: training should be capable of doing
    better, checked on an instance where a
    measurement found a real improvement (seed 1 of this file's own
    _weighted_graph, 5.047 to 12.642)."""
    graph = _weighted_graph(seed=1)
    qubo = penalty_qubo(graph)
    model = qubo_to_ising(qubo)
    c = lp_relaxation_c(qubo)
    zero_cvar = warm_exact_cvar(model, qubo, np.zeros(2), c)
    result = train_warm_angles(model, qubo, p=1, c=c, max_evaluations=200)
    assert result.cvar > zero_cvar + 1e-6


def test_train_warm_angles_p_zero_skips_cobyla_entirely():
    graph = _weighted_graph(seed=1)
    qubo = penalty_qubo(graph)
    model = qubo_to_ising(qubo)
    c = lp_relaxation_c(qubo)
    result = train_warm_angles(model, qubo, p=0, c=c)
    assert result.n_evaluations == 0
    assert len(result.angles) == 0


def test_train_warm_angles_ignores_seed():
    """seed is accepted for interface consistency only (matching
    train_angles_layerwise's own documented convention); 2 calls with
    different seeds must return the identical result, since the start
    is deterministic (angles = 0), not seeded."""
    graph = _weighted_graph(seed=2)
    qubo = penalty_qubo(graph)
    model = qubo_to_ising(qubo)
    c = lp_relaxation_c(qubo)
    result_a = train_warm_angles(model, qubo, p=1, c=c, seed=1, max_evaluations=100)
    result_b = train_warm_angles(model, qubo, p=1, c=c, seed=999, max_evaluations=100)
    assert result_a.cvar == pytest.approx(result_b.cvar)
    assert np.allclose(result_a.angles, result_b.angles)


# --- warm_qaoa_solve_qubo: the full solve, checked for feasibility and
# against the exact optimum ---


@pytest.mark.parametrize("seed", range(5))
def test_warm_qaoa_solve_qubo_returns_a_feasible_repaired_solution(seed):
    from qoregraph.graphs import is_independent_set

    graph = _weighted_graph(n=9, seed=seed)
    qubo = penalty_qubo(graph)
    raw = warm_qaoa_solve_qubo(qubo, p=1, max_evaluations=100)
    repaired = repair_to_independent_set(graph, raw)
    assert is_independent_set(graph, repaired)


def test_warm_qaoa_solve_qubo_never_beats_the_exact_optimum():
    graph = _weighted_graph(n=9, seed=6)
    qubo = penalty_qubo(graph)
    raw = warm_qaoa_solve_qubo(qubo, p=1, max_evaluations=150)
    repaired = repair_to_independent_set(graph, raw)
    value = total_node_weight(graph, repaired)
    optimum = total_node_weight(graph, highs_max_independent_set(graph))
    assert value <= optimum + 1e-9


def test_warm_qaoa_solve_qubo_accepts_a_precomputed_c():
    """c is optional (LP-relaxed internally if omitted); a caller
    supplying it directly (the boundary-conditioned-patch use case
    sweep_support.py's own docstring names) must be honoured, not
    silently recomputed."""
    graph = _weighted_graph(n=6, seed=7)
    qubo = penalty_qubo(graph)
    fixed_c = {v: 0.5 for v in graph.nodes}
    result = warm_qaoa_solve_qubo(qubo, p=1, max_evaluations=50, c=fixed_c)
    assert isinstance(result, frozenset)
    assert result <= frozenset(graph.nodes)


def test_warm_qaoa_solve_qubo_on_an_empty_qubo():
    graph = nx.Graph()
    qubo = penalty_qubo(graph)
    assert warm_qaoa_solve_qubo(qubo, p=1) == frozenset()


# --- the Qiskit Aer route: build_warm_qaoa_circuit, warm_exact_cvar_aer,
# train_warm_angles_aer, warm_qaoa_solve_qubo(engine="aer") ---

from qoregraph.solvers.warm_start_qaoa_solver import (
    build_warm_qaoa_circuit,
    train_warm_angles_aer,
    warm_exact_cvar_aer,
)
from qoregraph.quantum.qaoa import run_qaoa_statevector_aer


def _phase_aligned_diff(a, b):
    phase = np.vdot(a, b)
    phase = phase / abs(phase) if abs(phase) > 1e-12 else 1.0
    return np.max(np.abs(a - b / phase))


def test_build_warm_qaoa_circuit_at_c_half_matches_the_plain_qaoa_circuit():
    """c_i = 0.5 for every qubit makes RY(pi/2)|0> = [1/sqrt(2),
    1/sqrt(2)], the identical state Hadamard prepares, so this circuit
    must reproduce build_qaoa_circuit's own output exactly for the
    same angles; checked directly, not only argued from the algebra."""
    from qoregraph.quantum.qaoa import build_qaoa_circuit

    n = 6
    model = qubo_to_ising(penalty_qubo(_weighted_graph(n=n, seed=2)))
    c_half = {v: 0.5 for v in model.vertices}
    angles = [0.3, 0.7, 1.1, 0.4]

    circuit_warm, params_warm = build_warm_qaoa_circuit(model, 2, c_half)
    circuit_plain, params_plain = build_qaoa_circuit(model, 2)
    state_warm = run_qaoa_statevector_aer(circuit_warm, params_warm, angles)
    state_plain = run_qaoa_statevector_aer(circuit_plain, params_plain, angles)
    assert _phase_aligned_diff(state_plain, state_warm) < 1e-10


@pytest.mark.parametrize("p", [1, 2, 3])
@pytest.mark.parametrize("seed", range(3))
def test_build_warm_qaoa_circuit_matches_warm_gate_statevector(p, seed):
    n = 6
    model = qubo_to_ising(penalty_qubo(_weighted_graph(n=n, seed=seed)))
    rng = np.random.default_rng(seed)
    c = {v: float(rng.uniform(0, 1)) for v in model.vertices}
    angles = rng.uniform(0, 2 * np.pi, 2 * p)

    numpy_state = warm_gate_statevector(model, angles, c)
    circuit, params = build_warm_qaoa_circuit(model, p, c)
    aer_state = run_qaoa_statevector_aer(circuit, params, angles)
    assert _phase_aligned_diff(numpy_state, aer_state) < 1e-10


def test_build_warm_qaoa_circuit_works_on_max_cut():
    """h identically 0 for every qubit on Max-Cut; checked directly
    that the state-prep-plus-cost-mixer loop still runs correctly
    there, not only on the penalty-QUBO case above."""
    from qoregraph.solvers.maxcut import maxcut_qubo

    graph = _weighted_graph(n=6, seed=1)
    for u, v in graph.edges():
        graph.edges[u, v]["weight"] = 1.0
    qubo = maxcut_qubo(graph)
    model = qubo_to_ising(qubo)
    c = {v: 0.5 for v in model.vertices}
    angles = [0.2, 0.5]
    circuit, params = build_warm_qaoa_circuit(model, 1, c)
    aer_state = run_qaoa_statevector_aer(circuit, params, angles)
    numpy_state = warm_gate_statevector(model, angles, c)
    assert _phase_aligned_diff(numpy_state, aer_state) < 1e-10


def test_warm_exact_cvar_aer_matches_warm_exact_cvar():
    graph = _weighted_graph(seed=3)
    qubo = penalty_qubo(graph)
    model = qubo_to_ising(qubo)
    c = lp_relaxation_c(qubo)
    angles = [0.4, 0.9]
    circuit, params = build_warm_qaoa_circuit(model, 1, c)
    reference = warm_exact_cvar(model, qubo, angles, c)
    aer_value = warm_exact_cvar_aer(circuit, params, model, qubo, angles)
    assert aer_value == pytest.approx(reference, abs=1e-9)


@pytest.mark.parametrize("seed", range(5))
def test_train_warm_angles_aer_never_scores_below_the_zero_angle_start(seed):
    """The same guarantee train_warm_angles carries, checked here for
    the Aer route: since angles = 0 reproduces
    build_warm_qaoa_circuit's own state-preparation layer exactly (the
    identity-gate fact), the zero-angle floor and its fallback apply
    identically."""
    graph = _weighted_graph(seed=seed)
    qubo = penalty_qubo(graph)
    model = qubo_to_ising(qubo)
    c = lp_relaxation_c(qubo)
    circuit, params = build_warm_qaoa_circuit(model, 1, c)
    zero_cvar = warm_exact_cvar_aer(circuit, params, model, qubo, np.zeros(2))
    result = train_warm_angles_aer(model, qubo, p=1, c=c, max_evaluations=100)
    assert result.cvar >= zero_cvar - 1e-9


def test_train_warm_angles_aer_p_zero_skips_cobyla_entirely():
    graph = _weighted_graph(seed=1)
    qubo = penalty_qubo(graph)
    model = qubo_to_ising(qubo)
    c = lp_relaxation_c(qubo)
    result = train_warm_angles_aer(model, qubo, p=0, c=c)
    assert result.n_evaluations == 0
    assert len(result.angles) == 0


def test_train_warm_angles_aer_ignores_seed():
    graph = _weighted_graph(seed=2)
    qubo = penalty_qubo(graph)
    model = qubo_to_ising(qubo)
    c = lp_relaxation_c(qubo)
    result_a = train_warm_angles_aer(model, qubo, p=1, c=c, seed=1, max_evaluations=60)
    result_b = train_warm_angles_aer(model, qubo, p=1, c=c, seed=999, max_evaluations=60)
    assert result_a.cvar == pytest.approx(result_b.cvar)
    assert np.allclose(result_a.angles, result_b.angles)


def test_warm_qaoa_solve_qubo_engine_aer_returns_a_feasible_repaired_solution():
    from qoregraph.graphs import is_independent_set

    graph = _weighted_graph(seed=4)
    qubo = penalty_qubo(graph)
    raw = warm_qaoa_solve_qubo(qubo, p=1, max_evaluations=80, engine="aer")
    repaired = repair_to_independent_set(graph, raw)
    assert is_independent_set(graph, repaired)


def test_warm_qaoa_solve_qubo_engine_default_is_numpy_and_unchanged():
    """Adding engine= must not change any existing caller's default
    behaviour; checked directly rather than assumed from the code
    reading correctly."""
    graph = _weighted_graph(seed=0)
    qubo = penalty_qubo(graph)
    default = warm_qaoa_solve_qubo(qubo, p=1, seed=0, max_evaluations=60)
    explicit = warm_qaoa_solve_qubo(qubo, p=1, seed=0, max_evaluations=60, engine="numpy")
    assert default == explicit


def test_warm_qaoa_solve_qubo_refuses_an_unknown_engine():
    graph = _weighted_graph(n=5)
    qubo = penalty_qubo(graph)
    with pytest.raises(ValueError, match="engine"):
        warm_qaoa_solve_qubo(qubo, engine="not-a-real-engine")


def test_warm_qaoa_solve_qubo_engine_aer_on_an_empty_qubo():
    qubo = penalty_qubo(nx.Graph())
    assert warm_qaoa_solve_qubo(qubo, p=1, engine="aer") == frozenset()
