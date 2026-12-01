"""Cross-checks for the QAOA circuit layer.

The central claim under test throughout: dense_statevector (a slow,
literal exponential of the full cost and mixer operators) and
gate_statevector (the large-n local-gate route) are 2 independent
constructions of the same unitary, with no Trotter error between them,
so they must agree to machine precision, not approximately. Every other
test either verifies the QUBO-to-Ising conversion by brute force or
checks a property (unitarity, symmetry, boundedness) that holds
regardless of which route computed the state.
"""

from __future__ import annotations

import itertools

import networkx as nx
import numpy as np
import pytest

from qoregraph.solvers.maxcut import maxcut_qubo
from qoregraph.quantum.ising import qubo_to_ising
from qoregraph.quantum.qaoa import (
    _basis_spins,
    apply_single_qubit_gate,
    MAX_STATEVECTOR_N,
    correlator,
    dense_statevector,
    gate_statevector,
    grover_mixer_apply,
    grover_mixer_dense_statevector,
    grover_mixer_gate_statevector,
    initial_state,
    single_qubit_expectation,
)
from qoregraph.reduction.reformulate import penalty_qubo, profit_cover_weighted_qubo


def _random_graph(seed, n=5, p=0.5):
    return nx.erdos_renyi_graph(n, p, seed=seed)


# --- the QUBO-to-Ising conversion, checked by brute force -------------------


def _assert_ising_matches_qubo_everywhere(qubo):
    model = qubo_to_ising(qubo)
    for bits in itertools.product([0, 1], repeat=model.n):
        chosen = {model.vertices[i] for i, b in enumerate(bits) if b == 1}
        f = qubo.evaluate(chosen)
        z = np.array([1 - 2 * b for b in bits])
        h_val = model.offset + float(z @ model.h)
        for (i, j), Jij in model.J.items():
            h_val += Jij * z[i] * z[j]
        assert h_val == pytest.approx(f), (bits, f, h_val)


@pytest.mark.parametrize("seed", range(8))
def test_ising_matches_penalty_qubo_everywhere(seed):
    g = _random_graph(seed, n=5, p=0.5)
    _assert_ising_matches_qubo_everywhere(penalty_qubo(g))


@pytest.mark.parametrize("seed", range(8))
def test_ising_matches_profit_qubo_everywhere(seed):
    g = _random_graph(seed, n=5, p=0.5)
    _assert_ising_matches_qubo_everywhere(profit_cover_weighted_qubo(g))


@pytest.mark.parametrize("seed", range(8))
def test_ising_matches_maxcut_qubo_everywhere(seed):
    g = _random_graph(seed, n=5, p=0.5)
    _assert_ising_matches_qubo_everywhere(maxcut_qubo(g))


def test_ising_matches_weighted_penalty_qubo():
    g = nx.erdos_renyi_graph(5, 0.6, seed=3)
    weights = {v: 1.0 + (v % 4) for v in g.nodes}
    nx.set_node_attributes(g, weights, "weight")
    _assert_ising_matches_qubo_everywhere(penalty_qubo(g))


# --- basic circuit properties ------------------------------------------------


def test_p_zero_is_uniform_superposition_with_zero_correlation():
    g = nx.path_graph(4)
    model = qubo_to_ising(penalty_qubo(g))
    state = gate_statevector(model, [])
    assert state == pytest.approx(initial_state(model.n))
    assert correlator(state, model.n, 0, 1) == pytest.approx(0.0, abs=1e-10)


@pytest.mark.parametrize("route", [gate_statevector, dense_statevector])
@pytest.mark.parametrize("seed", range(5))
def test_state_stays_normalized(route, seed):
    g = _random_graph(seed, n=5, p=0.4)
    model = qubo_to_ising(penalty_qubo(g))
    rng = np.random.default_rng(seed)
    angles = rng.uniform(0, 2 * np.pi, size=6)  # p = 3
    state = route(model, angles)
    assert np.sum(np.abs(state) ** 2) == pytest.approx(1.0)


def test_correlator_is_symmetric_and_bounded():
    g = nx.erdos_renyi_graph(6, 0.5, seed=1)
    model = qubo_to_ising(penalty_qubo(g))
    state = gate_statevector(model, [0.3, 0.7, 0.1, 0.4])
    for i in range(model.n):
        for j in range(model.n):
            cij = correlator(state, model.n, i, j)
            cji = correlator(state, model.n, j, i)
            assert cij == pytest.approx(cji)
            assert -1.0 - 1e-9 <= cij <= 1.0 + 1e-9


def test_single_qubit_expectation_bounded():
    g = nx.erdos_renyi_graph(5, 0.4, seed=2)
    model = qubo_to_ising(penalty_qubo(g))
    state = gate_statevector(model, [0.2, 0.6])
    for i in range(model.n):
        assert -1.0 - 1e-9 <= single_qubit_expectation(state, model.n, i) <= 1.0 + 1e-9


# --- hand-derived single-qubit case ------------------------------------------


@pytest.mark.parametrize("gamma,beta", [(0.3, 0.5), (1.1, -0.4), (0.0, 0.7), (0.9, 0.0)])
def test_hand_derived_single_qubit_p1(gamma, beta):
    """1 isolated vertex, unweighted, penalty QUBO f(x) = x. h = -0.5,
    offset = 0.5, no J term. Worked by hand:

    cost phase on bit 0 (z=+1): exp(i*gamma*(0.5 - 0.5)) = 1
    cost phase on bit 1 (z=-1): exp(i*gamma*(0.5 + 0.5)) = exp(i*gamma)
    state after cost: (1, exp(i*gamma)) / sqrt(2)
    mixer RX(2*beta) = [[cos(beta), -i sin(beta)], [-i sin(beta), cos(beta)]]
    amp0 = [cos(beta) - i sin(beta) exp(i*gamma)] / sqrt(2)
    amp1 = [-i sin(beta) + cos(beta) exp(i*gamma)] / sqrt(2)
    """
    g = nx.Graph()
    g.add_node(0)
    model = qubo_to_ising(penalty_qubo(g))
    assert model.n == 1

    expected_amp0 = (np.cos(beta) - 1j * np.sin(beta) * np.exp(1j * gamma)) / np.sqrt(2)
    expected_amp1 = (-1j * np.sin(beta) + np.cos(beta) * np.exp(1j * gamma)) / np.sqrt(2)

    for route in (gate_statevector, dense_statevector):
        state = route(model, [gamma, beta])
        assert state[0] == pytest.approx(expected_amp0)
        assert state[1] == pytest.approx(expected_amp1)


# --- the central cross-check: dense vs gate route ----------------------------


@pytest.mark.parametrize("seed", range(15))
def test_dense_and_gate_routes_agree_exactly_penalty(seed):
    g = nx.erdos_renyi_graph(5, 0.5, seed=seed)
    model = qubo_to_ising(penalty_qubo(g))
    rng = np.random.default_rng(seed)
    angles = rng.uniform(0, 2 * np.pi, size=4)  # p = 2
    dense = dense_statevector(model, angles)
    gate = gate_statevector(model, angles)
    assert dense == pytest.approx(gate, abs=1e-9)


@pytest.mark.parametrize("seed", range(10))
def test_dense_and_gate_routes_agree_exactly_profit(seed):
    g = nx.erdos_renyi_graph(5, 0.5, seed=seed)
    model = qubo_to_ising(profit_cover_weighted_qubo(g))
    rng = np.random.default_rng(seed)
    angles = rng.uniform(0, 2 * np.pi, size=6)  # p = 3
    dense = dense_statevector(model, angles)
    gate = gate_statevector(model, angles)
    assert dense == pytest.approx(gate, abs=1e-9)


@pytest.mark.parametrize("seed", range(10))
def test_dense_and_gate_routes_agree_exactly_maxcut(seed):
    g = nx.erdos_renyi_graph(5, 0.5, seed=seed)
    model = qubo_to_ising(maxcut_qubo(g))
    rng = np.random.default_rng(seed)
    angles = rng.uniform(0, 2 * np.pi, size=4)
    dense = dense_statevector(model, angles)
    gate = gate_statevector(model, angles)
    assert dense == pytest.approx(gate, abs=1e-9)


def test_correlators_agree_between_routes_on_weighted_graph():
    g = nx.erdos_renyi_graph(6, 0.5, seed=7)
    weights = {v: 1.0 + (v % 3) for v in g.nodes}
    nx.set_node_attributes(g, weights, "weight")
    model = qubo_to_ising(penalty_qubo(g))
    angles = [0.4, 0.6, 0.2, 0.5]
    dense = dense_statevector(model, angles)
    gate = gate_statevector(model, angles)
    for i in range(model.n):
        for j in range(model.n):
            assert correlator(dense, model.n, i, j) == pytest.approx(
                correlator(gate, model.n, i, j), abs=1e-9
            )


def test_guard_rejects_n_above_cap():
    g = nx.complete_graph(MAX_STATEVECTOR_N + 1)
    model = qubo_to_ising(penalty_qubo(g))
    with pytest.raises(ValueError):
        gate_statevector(model, [0.1, 0.2])
    with pytest.raises(ValueError):
        dense_statevector(model, [0.1, 0.2])


def test_odd_length_angles_rejected():
    g = nx.path_graph(3)
    model = qubo_to_ising(penalty_qubo(g))
    with pytest.raises(ValueError):
        gate_statevector(model, [0.1, 0.2, 0.3])


# --- the Grover mixer (complete-graph CTQW), a distinct mixer ----


@pytest.mark.parametrize("seed", range(8))
def test_grover_mixer_two_routes_agree_to_machine_precision(seed):
    """The same claim test_gate_matches_dense_statevector makes for the
    standard mixer, here for the Grover mixer's own 2 independent
    routes: the closed-form formula and a literal dense matrix
    exponential via scipy.linalg.expm."""
    g = _random_graph(seed, n=5, p=0.5)
    model = qubo_to_ising(maxcut_qubo(g))
    rng = np.random.default_rng(seed)
    angles = rng.uniform(0, 2 * np.pi, size=4)  # p = 2
    fast = grover_mixer_gate_statevector(model, angles)
    slow = grover_mixer_dense_statevector(model, angles)
    assert np.allclose(fast, slow, atol=1e-9)


@pytest.mark.parametrize("seed", range(5))
def test_grover_mixer_preserves_normalisation(seed):
    g = _random_graph(seed, n=6, p=0.4)
    model = qubo_to_ising(maxcut_qubo(g))
    rng = np.random.default_rng(seed)
    angles = rng.uniform(0, 2 * np.pi, size=6)  # p = 3
    state = grover_mixer_gate_statevector(model, angles)
    assert np.sum(np.abs(state) ** 2) == pytest.approx(1.0, abs=1e-9)


def test_grover_mixer_differs_from_standard_mixer():
    """The whole point of offering it as a comparison: it must produce a
    different distribution from the standard
    mixer under different angles."""
    g = nx.erdos_renyi_graph(6, 0.5, seed=1)
    model = qubo_to_ising(maxcut_qubo(g))
    angles = [0.4, 0.9, 0.6, 1.2]
    standard = gate_statevector(model, angles)
    walk = grover_mixer_gate_statevector(model, angles)
    assert not np.allclose(np.abs(standard) ** 2, np.abs(walk) ** 2)


def test_grover_mixer_matches_complete_graph_ctqw_at_the_derived_rescaling():
    """The mathematical claim the module docstring makes, checked
    directly: the Grover mixer at parameter beta is exactly the CTQW
    generated by the complete graph's adjacency matrix (J - I) at time
    t = -beta / 2^n, up to a global phase.
    Checked via a fully independent construction (the literal
    2^n-by-2^n complete-graph adjacency matrix, exponentiated by
    scipy.linalg.expm), not by reusing grover_mixer_dense_statevector's
    own matrix.
    """
    from scipy.linalg import expm

    n = 4
    dim = 2**n
    beta = 0.73
    uniform = np.full(dim, 1.0 / np.sqrt(dim))
    grover_generator = np.eye(dim) - np.outer(uniform, uniform)
    grover_matrix = expm(-1j * beta * grover_generator)

    complete_graph_adjacency = np.ones((dim, dim)) - np.eye(dim)
    t = -beta / dim
    ctqw_matrix = expm(-1j * t * complete_graph_adjacency)

    rng = np.random.default_rng(0)
    psi = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    psi /= np.linalg.norm(psi)

    out_grover = grover_matrix @ psi
    out_ctqw = ctqw_matrix @ psi
    # Compare up to a global phase: align phases at the first nonzero entry.
    phase = out_grover[0] / out_ctqw[0]
    assert np.allclose(out_ctqw * phase, out_grover, atol=1e-9)


def test_grover_mixer_apply_matches_direct_projector_formula():
    """grover_mixer_apply's own closed form against the most literal
    possible restatement of exp(-i beta (I - |s><s|)) applied to a
    state: build |s> explicitly, project, and combine, rather than
    trusting the mean() simplification silently."""
    rng = np.random.default_rng(2)
    n = 5
    dim = 2**n
    state = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    state /= np.linalg.norm(state)
    beta = 1.3

    uniform = np.full(dim, 1.0 / np.sqrt(dim))
    overlap = np.vdot(uniform, state)
    projection = overlap * uniform
    expected = projection + np.exp(-1j * beta) * (state - projection)

    got = grover_mixer_apply(state, beta)
    assert np.allclose(got, expected, atol=1e-12)


# --- qubit addressing ---------------------------------------------------------


@pytest.mark.parametrize("qubit", range(4))
def test_single_qubit_gate_addresses_the_qubit_the_basis_helper_names(qubit):
    """X on qubit q of |0...0> must land on basis index 2^q.

    _basis_spins defines qubit q as bit q of the basis index, and that
    definition is what cost_unitary_diagonal, correlator, and every
    decode read. A gate that took the qubit number as a tensor axis
    would address qubit n - 1 - q instead, which no uniform layer can
    expose because the mixer applies the same gate to every qubit.
    """
    n = 4
    state = np.zeros(2**n, dtype=complex)
    state[0] = 1.0
    flip = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    moved = apply_single_qubit_gate(state, n, qubit, flip)
    assert int(np.argmax(np.abs(moved))) == 1 << qubit
    assert _basis_spins(n)[1 << qubit][qubit] == -1


def test_single_qubit_gate_leaves_the_other_qubits_alone():
    n = 3
    state = np.zeros(2**n, dtype=complex)
    state[0b101] = 1.0
    flip = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    moved = apply_single_qubit_gate(state, n, 1, flip)
    assert int(np.argmax(np.abs(moved))) == 0b111


# --- Qiskit Aer circuit layer: build_qaoa_circuit, run_qaoa_statevector_aer,
# run_qaoa_sampled_aer. Every claim checked against gate_statevector, the
# already-verified numpy reference, not asserted on its own. ---

from qoregraph.quantum.qaoa import (
    MAX_STATEVECTOR_N,
    build_qaoa_circuit,
    run_qaoa_sampled_aer,
    run_qaoa_statevector_aer,
)


def _phase_aligned_diff(a, b):
    phase = np.vdot(a, b)
    phase = phase / abs(phase) if abs(phase) > 1e-12 else 1.0
    return np.max(np.abs(a - b / phase))


@pytest.mark.parametrize("p", [1, 2, 3])
@pytest.mark.parametrize("seed", range(4))
def test_aer_statevector_matches_gate_statevector_on_a_penalty_qubo(p, seed):
    graph = nx.erdos_renyi_graph(7, 0.5, seed=seed)
    nx.set_node_attributes(graph, {v: float(1 + v % 3) for v in graph}, "weight")
    model = qubo_to_ising(penalty_qubo(graph))
    rng = np.random.default_rng(seed)
    angles = rng.uniform(0, 2 * np.pi, 2 * p)

    numpy_state = gate_statevector(model, angles)
    circuit, params = build_qaoa_circuit(model, p)
    aer_state = run_qaoa_statevector_aer(circuit, params, angles)
    assert _phase_aligned_diff(numpy_state, aer_state) < 1e-10


@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize("seed", range(3))
def test_aer_statevector_matches_gate_statevector_on_max_cut(p, seed):
    """Max-Cut has h identically 0 for every qubit, so this checks the
    RZZ-only path (no RZ gates at all), a different code
    path from the penalty-QUBO case above, not merely a repeat of it."""
    graph = nx.erdos_renyi_graph(7, 0.5, seed=seed)
    for u, v in graph.edges():
        graph.edges[u, v]["weight"] = 1.0
    model = qubo_to_ising(maxcut_qubo(graph))
    assert max(abs(model.h)) == 0.0
    rng = np.random.default_rng(seed + 20)
    angles = rng.uniform(0, 2 * np.pi, 2 * p)

    numpy_state = gate_statevector(model, angles)
    circuit, params = build_qaoa_circuit(model, p)
    aer_state = run_qaoa_statevector_aer(circuit, params, angles)
    assert _phase_aligned_diff(numpy_state, aer_state) < 1e-10
    assert "rz" not in {instr.operation.name for instr in circuit.data}


def test_build_qaoa_circuit_gives_a_fresh_parameter_vector_each_call():
    """assign_parameters via dict(zip(params, angles)) requires params
    to belong to the specific circuit it is bound into; a stale
    ParameterVector from a previous call must not silently work."""
    graph = nx.erdos_renyi_graph(5, 0.5, seed=1)
    model = qubo_to_ising(maxcut_qubo(graph))
    circuit1, params1 = build_qaoa_circuit(model, p=1)
    circuit2, params2 = build_qaoa_circuit(model, p=1)
    assert circuit1 is not circuit2
    assert params1 is not params2
    bound = circuit1.assign_parameters(dict(zip(params1, [0.3, 0.7])))
    assert bound.num_parameters == 0


def test_run_qaoa_statevector_aer_refuses_above_max_statevector_n():
    """A real regression class, checked directly here the same way
    quantum/dcqo.py's own equivalent function was found to need it:
    building an Aer circuit bypasses this module's own _guard_n unless
    the Aer execution function checks explicitly."""
    n = MAX_STATEVECTOR_N + 3
    graph = nx.erdos_renyi_graph(n, 0.05, seed=1)
    model = qubo_to_ising(maxcut_qubo(graph))
    circuit, params = build_qaoa_circuit(model, p=1)
    with pytest.raises(ValueError, match="MAX_STATEVECTOR_N"):
        run_qaoa_statevector_aer(circuit, params, [0.1, 0.2])


def test_aer_sampled_counts_decode_agrees_with_statevector_argmax():
    graph = nx.erdos_renyi_graph(7, 0.5, seed=4)
    nx.set_node_attributes(graph, {v: float(1 + v % 3) for v in graph}, "weight")
    model = qubo_to_ising(penalty_qubo(graph))
    rng = np.random.default_rng(4)
    angles = rng.uniform(0, 2 * np.pi, 4)
    circuit, params = build_qaoa_circuit(model, p=2)

    state = run_qaoa_statevector_aer(circuit, params, angles)
    sv_argmax = int(np.argmax(np.abs(state) ** 2))

    counts = run_qaoa_sampled_aer(circuit, params, angles, shots=4000, seed=1)
    most_sampled = max(counts, key=counts.get)
    sampled_index = int(most_sampled, 2)
    assert sampled_index == sv_argmax


def test_run_qaoa_sampled_aer_is_reproducible_given_a_seed():
    graph = nx.erdos_renyi_graph(8, 0.4, seed=2)
    model = qubo_to_ising(maxcut_qubo(graph))
    circuit, params = build_qaoa_circuit(model, p=1)
    angles = [0.4, 0.9]
    first = run_qaoa_sampled_aer(circuit, params, angles, shots=1500, seed=5)
    second = run_qaoa_sampled_aer(circuit, params, angles, shots=1500, seed=5)
    assert first == second
