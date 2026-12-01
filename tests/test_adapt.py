"""ADAPT-QAOA: the gradient identity, the ladder, and the first operator.

The closed form for the selection score is a hypothesis until it is
reproduced a second way, so the first test finite-differences the
energy of the circuit the score is about and requires the 2 to agree.
Everything else follows from that: if the score were wrong the growth
would still run and still return an answer, which is exactly why the
check has to be direct.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from qoregraph.quantum.adapt import (
    adapt_qaoa,
    build_pool,
    energy_diagonal,
    gradient_score,
)
from qoregraph.quantum.ising import qubo_to_ising
from qoregraph.quantum.qaoa import initial_state
from qoregraph.reduction.reformulate import penalty_qubo


def _model(n=5, seed=0, weighted=True):
    graph = nx.erdos_renyi_graph(n, 0.45, seed=seed)
    if weighted:
        nx.set_node_attributes(graph, {v: float(1 + v % 3) for v in graph}, "weight")
    return qubo_to_ising(penalty_qubo(graph))


@pytest.mark.parametrize("seed", range(4))
def test_the_score_is_the_derivative_of_the_energy(seed):
    """<psi| i[H, A] |psi> against a central difference of the energy of
    exp(-i theta A)|psi>, which is the quantity the score claims to be."""
    model = _model(seed=seed)
    diagonal = energy_diagonal(model)
    rng = np.random.default_rng(seed)
    state = rng.normal(size=1 << model.n) + 1j * rng.normal(size=1 << model.n)
    state = state / np.linalg.norm(state)

    step = 1e-5
    for operator in build_pool(model.n)[:5]:
        plus = operator.evolve(state, model.n, step)
        minus = operator.evolve(state, model.n, -step)
        finite = (
            float(np.sum(np.abs(plus) ** 2 * diagonal)) - float(np.sum(np.abs(minus) ** 2 * diagonal))
        ) / (2 * step)
        assert gradient_score(state, diagonal, operator, model.n) == pytest.approx(finite, abs=1e-5)


def test_only_the_y_operators_move_the_energy_from_the_uniform_state():
    """At the uniform superposition the state and the Hamiltonian are
    both real, so every X score is 0 and the first operator the growth
    can choose is a Y, which is also the form the counterdiabatic term
    takes."""
    model = _model()
    diagonal = energy_diagonal(model)
    state = initial_state(model.n)
    for operator in build_pool(model.n):
        score = abs(gradient_score(state, diagonal, operator, model.n))
        if operator.axis == "x":
            assert score == pytest.approx(0.0, abs=1e-12)
        else:
            assert score > 0.0 or abs(model.h[operator.qubits[0]]) < 1e-12


@pytest.mark.parametrize("seed", range(4))
def test_the_energy_ladder_never_falls(seed):
    result = adapt_qaoa(_model(seed=seed), max_rounds=4)
    ladder = np.array(result.energy_by_round)
    assert np.all(np.diff(ladder) >= -1e-9)


def test_the_operator_sequence_is_recorded_and_matches_the_angles():
    result = adapt_qaoa(_model(), max_rounds=3)
    assert len(result.sequence) == len(result.energy_by_round)
    assert result.angles.shape == (2 * len(result.sequence),)
    assert all(isinstance(name, str) for name in result.sequence)


def test_the_first_operator_is_a_y_operator():
    result = adapt_qaoa(_model(seed=1), max_rounds=2)
    assert result.sequence[0].startswith("Y")


def test_the_growth_reports_which_bound_stopped_it():
    result = adapt_qaoa(_model(), max_rounds=2)
    assert result.stopped_on in ("gradient", "rounds")


def test_a_threshold_above_every_score_stops_before_the_first_round():
    result = adapt_qaoa(_model(), max_rounds=4, gradient_threshold=1e9)
    assert result.sequence == ()
    assert result.stopped_on == "gradient"


def test_the_pool_holds_the_uniform_field_and_both_single_qubit_axes():
    pool = build_pool(3)
    assert pool[0].name == "X-all" and pool[0].qubits == (0, 1, 2)
    assert {p.name for p in pool[1:]} == {"X0", "X1", "X2", "Y0", "Y1", "Y2"}


def test_the_growth_takes_no_seed_and_does_not_move():
    model = _model(seed=3)
    first = adapt_qaoa(model, max_rounds=3)
    second = adapt_qaoa(model, max_rounds=3)
    assert first.sequence == second.sequence
    assert np.allclose(first.angles, second.angles)


def test_a_round_limit_below_one_is_refused():
    with pytest.raises(ValueError, match="max_rounds must be at least 1"):
        adapt_qaoa(_model(), max_rounds=0)


# --- adapt_qaoa_aer / build_adapt_qaoa_circuit: the Qiskit Aer route
# for the per-round training step (gradient selection stays on numpy
# in both engines, quantum/adapt.py's own module comment states why) ---

from qoregraph.quantum.adapt import adapt_qaoa_aer, build_adapt_qaoa_circuit
from qoregraph.quantum.qaoa import run_qaoa_statevector_aer


def test_build_adapt_qaoa_circuit_reproduces_a_completed_numpy_run_exactly():
    """The load-bearing check: given the identical sequence and angles
    a numpy run already produced, this circuit's own energy must match
    to machine precision, checked directly rather than only argued
    from the gate algebra (RX for x-axis, RY for y-axis, both at
    2*beta, the same convention build_qaoa_circuit uses)."""
    model = _model(n=7, seed=1)
    numpy_result = adapt_qaoa(model, max_rounds=3, max_evaluations_per_round=60)
    pool = build_pool(model.n)
    by_name = {op.name: op for op in pool}
    sequence_ops = [by_name[name] for name in numpy_result.sequence]

    circuit, params = build_adapt_qaoa_circuit(model, tuple(sequence_ops))
    aer_state = run_qaoa_statevector_aer(circuit, params, numpy_result.angles)
    diagonal = energy_diagonal(model)
    aer_energy = float(np.sum(np.abs(aer_state) ** 2 * diagonal))
    assert aer_energy == pytest.approx(numpy_result.energy, abs=1e-9)


def test_build_adapt_qaoa_circuit_handles_the_uniform_x_all_mixer():
    """X-all acts on every qubit at once, a structurally different
    PoolOperator shape from a single-qubit X or Y; checked on its own
    rather than only whichever shape a random run happens to pick."""
    model = _model(n=5, seed=2)
    pool = build_pool(model.n)
    x_all = next(op for op in pool if op.name == "X-all")
    circuit, params = build_adapt_qaoa_circuit(model, (x_all,))
    assert circuit.num_parameters == 2
    angles = [0.4, 0.7]
    aer_state = run_qaoa_statevector_aer(circuit, params, angles)
    assert aer_state.shape == (2**model.n,)


@pytest.mark.parametrize("seed", range(3))
def test_aer_route_reaches_a_valid_result_on_max_cut(seed):
    """h identically 0 for every qubit on Max-Cut; checked directly
    that the growth and training still run correctly there."""
    from qoregraph.solvers.maxcut import maxcut_qubo

    graph = nx.erdos_renyi_graph(6, 0.5, seed=seed)
    for u, v in graph.edges():
        graph.edges[u, v]["weight"] = 1.0
    model = qubo_to_ising(maxcut_qubo(graph))
    result = adapt_qaoa_aer(model, max_rounds=2, max_evaluations_per_round=40)
    assert len(result.sequence) == len(result.angles) // 2


@pytest.mark.parametrize("seed", range(20))
def test_aer_route_energy_ladder_is_monotone(seed):
    """The identity-gate argument (angles = 0 reproduces the previous
    round's state exactly) is algebraic, not numpy-specific, so it
    must hold for the Aer route too; checked directly on the ladder,
    separately from the numpy proof."""
    model = _model(n=7, seed=seed)
    result = adapt_qaoa_aer(model, max_rounds=3, max_evaluations_per_round=40)
    ladder = result.energy_by_round
    assert all(ladder[i] >= ladder[i - 1] - 1e-9 for i in range(1, len(ladder)))


def test_aer_route_takes_no_seed_and_does_not_move():
    model = _model(seed=3)
    first = adapt_qaoa_aer(model, max_rounds=2, max_evaluations_per_round=30)
    second = adapt_qaoa_aer(model, max_rounds=2, max_evaluations_per_round=30)
    assert first.sequence == second.sequence
    assert np.allclose(first.angles, second.angles)


def test_aer_round_limit_below_one_is_refused():
    with pytest.raises(ValueError, match="max_rounds must be at least 1"):
        adapt_qaoa_aer(_model(), max_rounds=0)


# --- a fixed bug: adapt_qaoa's and
# adapt_qaoa_aer's own docstrings claimed a statevector guard applied,
# but neither function called it, so a large n produced an
# uncatchable process crash (a SIGKILL from the OOM allocation, not a
# raiseable exception) rather than the clean ValueError every other
# quantum-circuit backend in this package gives. Checked directly that
# the fix holds at the boundary and does not disturb the n = 0 special
# case or ordinary-size runs, not only that the crash stopped. ---


def test_adapt_qaoa_refuses_above_the_statevector_cap():
    graph = nx.erdos_renyi_graph(24, 0.1, seed=1)
    model = qubo_to_ising(penalty_qubo(graph))
    with pytest.raises(ValueError, match="MAX_STATEVECTOR_N"):
        adapt_qaoa(model, max_rounds=1)


def test_adapt_qaoa_aer_refuses_above_the_statevector_cap():
    graph = nx.erdos_renyi_graph(24, 0.1, seed=1)
    model = qubo_to_ising(penalty_qubo(graph))
    with pytest.raises(ValueError, match="MAX_STATEVECTOR_N"):
        adapt_qaoa_aer(model, max_rounds=1)


def test_adapt_qaoa_still_works_exactly_at_the_cap():
    """The guard must refuse strictly above the cap, not at it; n = 22
    (MAX_STATEVECTOR_N itself) must still run."""
    graph = nx.erdos_renyi_graph(22, 0.05, seed=1)
    model = qubo_to_ising(penalty_qubo(graph))
    result = adapt_qaoa(model, max_rounds=1, max_evaluations_per_round=10)
    assert len(result.sequence) == 1


def test_adapt_qaoa_n_zero_is_still_unaffected_by_the_guard():
    """The n = 0 special case returns before the guard is reached; a
    real ordering question this fix had to get right, checked
    directly rather than assumed from the code reading correctly."""
    graph = nx.Graph()
    model = qubo_to_ising(penalty_qubo(graph))
    result = adapt_qaoa(model, max_rounds=1)
    assert result.stopped_on == "empty"


def test_aer_route_on_an_empty_model_returns_the_offset_energy():
    graph = nx.Graph()
    model = qubo_to_ising(penalty_qubo(graph))
    result = adapt_qaoa_aer(model, max_rounds=2)
    assert result.stopped_on == "empty"
    assert result.sequence == ()
    assert result.energy == pytest.approx(model.offset)


# --- adapt_solve_qubo's own engine parameter ---

from qoregraph.solvers.adapt_solver import ADAPT_ENGINES, adapt_solve_qubo


def test_solver_default_engine_is_numpy_and_unchanged():
    graph = nx.erdos_renyi_graph(6, 0.45, seed=0)
    nx.set_node_attributes(graph, {v: float(1 + v % 3) for v in graph}, "weight")
    qubo = penalty_qubo(graph)
    default = adapt_solve_qubo(qubo, max_rounds=2, max_evaluations_per_round=30)
    explicit = adapt_solve_qubo(qubo, max_rounds=2, max_evaluations_per_round=30, engine="numpy")
    assert default == explicit


def test_solver_engine_aer_returns_a_feasible_repaired_solution():
    from qoregraph.graphs import is_independent_set
    from qoregraph.reduction.repair import repair_to_independent_set

    graph = nx.erdos_renyi_graph(7, 0.45, seed=1)
    nx.set_node_attributes(graph, {v: float(1 + v % 3) for v in graph}, "weight")
    qubo = penalty_qubo(graph)
    raw = adapt_solve_qubo(qubo, max_rounds=2, max_evaluations_per_round=40, engine="aer")
    repaired = repair_to_independent_set(graph, raw)
    assert is_independent_set(graph, repaired)


def test_solver_refuses_an_unknown_engine():
    graph = nx.erdos_renyi_graph(5, 0.5, seed=0)
    qubo = penalty_qubo(graph)
    with pytest.raises(ValueError, match="engine must be one of"):
        adapt_solve_qubo(qubo, engine="not-a-real-engine")


def test_solver_engine_aer_on_an_empty_qubo():
    qubo = penalty_qubo(nx.Graph())
    assert adapt_solve_qubo(qubo, engine="aer") == frozenset()


def test_adapt_engines_constant_matches_the_actual_accepted_values():
    graph = nx.erdos_renyi_graph(5, 0.5, seed=1)
    qubo = penalty_qubo(graph)
    for engine in ADAPT_ENGINES:
        result = adapt_solve_qubo(qubo, engine=engine, max_rounds=1, max_evaluations_per_round=15)
        assert isinstance(result, frozenset)
