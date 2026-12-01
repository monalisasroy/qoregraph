"""Cross-checks for the qaoa-mps backend's own Qiskit Aer route
(quantum/mps.py's build_mps_hamiltonian and mps_energy_aer,
solvers/mps_solver.py's engine="aer").

Deliberately a separate file from test_mps.py, not a section inside
it: that file skips its entire contents when TeNPy is not installed
(pytest.importorskip at module level), but this route has no TeNPy
dependency at all, so its own tests must run regardless of whether the
optional "tn" extra is present, or a plain install (no extras) would
carry 0 coverage of this route.

The load-bearing check: mps_energy_aer must agree with the exact
expectation value computed directly from gate_statevector's own dense
state, at a bond dimension large enough that Aer's own truncation has
no effect, before anything about the engine="aer" solver wrapper is
trusted.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from qoregraph.quantum.ising import qubo_to_ising
from qoregraph.quantum.mps import build_mps_hamiltonian, mps_energy_aer
from qoregraph.quantum.qaoa import build_qaoa_circuit, gate_statevector
from qoregraph.reduction.reformulate import penalty_qubo
from qoregraph.reduction.repair import repair_to_independent_set
from qoregraph.solvers.baselines import highs_max_independent_set
from qoregraph.solvers.maxcut import maxcut_qubo
from qoregraph.solvers.mps_solver import MPS_ENGINES, mps_qaoa_solve_qubo
from qoregraph.solvers.qaoa_solver import SolverBudgetError
from qoregraph.graphs import is_independent_set, total_node_weight

FULL_CHI = 64  # well above 2**(n/2) for every n this file tests, so no truncation occurs


def _weighted_graph(n: int = 8, p: float = 0.4, seed: int = 1) -> nx.Graph:
    graph = nx.erdos_renyi_graph(n, p, seed=seed)
    nx.set_node_attributes(graph, {v: float(1 + v % 3) for v in graph}, "weight")
    return graph


def _exact_energy(model, angles) -> float:
    """<H> computed directly from gate_statevector's own dense state,
    an independent route from mps_energy_aer's own Estimator-based one,
    for the load-bearing cross-check this whole file rests on."""
    n = model.n
    state = gate_statevector(model, angles)
    probs = np.abs(state) ** 2
    total = 0.0
    for b in range(2**n):
        z = np.array([1 - 2 * ((b >> q) & 1) for q in range(n)])
        energy = model.offset + float(z @ model.h)
        for (i, j), Jij in model.J.items():
            energy += Jij * z[i] * z[j]
        total += probs[b] * energy
    return total


# --- build_mps_hamiltonian / mps_energy_aer: checked against the exact
# dense-state expectation, not only against each other ---


@pytest.mark.parametrize("p", [1, 2, 3])
@pytest.mark.parametrize("seed", range(3))
def test_mps_energy_aer_matches_the_exact_expectation_on_a_penalty_qubo(p, seed):
    graph = _weighted_graph(seed=seed)
    model = qubo_to_ising(penalty_qubo(graph))
    rng = np.random.default_rng(seed)
    angles = rng.uniform(0, 2 * np.pi, 2 * p)
    circuit, params = build_qaoa_circuit(model, p)

    aer_energy = mps_energy_aer(model, circuit, params, angles, chi_max=FULL_CHI)
    exact_energy = _exact_energy(model, angles)
    assert aer_energy == pytest.approx(exact_energy, abs=1e-6)


@pytest.mark.parametrize("seed", range(3))
def test_mps_energy_aer_matches_the_exact_expectation_on_max_cut(seed):
    """h identically 0 for every qubit on Max-Cut; checked directly
    that the combined-Hamiltonian observable still handles the
    RZZ-only, no-Z case correctly, not only the penalty-QUBO case."""
    graph = nx.erdos_renyi_graph(7, 0.5, seed=seed)
    for u, v in graph.edges():
        graph.edges[u, v]["weight"] = 1.0
    model = qubo_to_ising(maxcut_qubo(graph))
    rng = np.random.default_rng(seed + 10)
    angles = rng.uniform(0, 2 * np.pi, 4)
    circuit, params = build_qaoa_circuit(model, 2)

    aer_energy = mps_energy_aer(model, circuit, params, angles, chi_max=FULL_CHI)
    exact_energy = _exact_energy(model, angles)
    assert aer_energy == pytest.approx(exact_energy, abs=1e-6)


def test_mps_energy_aer_bond_dimension_genuinely_truncates():
    """A real check, not an assumption that the option is honoured: a
    small chi_max on a densely entangling instance must give a
    measurably different (wrong) answer, and a large one must recover
    the exact value, checked against the measured gap (chi_max = 1 gave a 0.034 to 0.156 error on a comparable
    instance; chi_max = 64 matched to 1.5e-12)."""
    graph = nx.erdos_renyi_graph(10, 0.7, seed=2)
    nx.set_node_attributes(graph, {v: float(1 + v % 4) for v in graph}, "weight")
    model = qubo_to_ising(penalty_qubo(graph))
    rng = np.random.default_rng(1)
    angles = rng.uniform(0, 2 * np.pi, 6)
    circuit, params = build_qaoa_circuit(model, 3)

    exact_energy = _exact_energy(model, angles)
    truncated_energy = mps_energy_aer(model, circuit, params, angles, chi_max=1)
    full_energy = mps_energy_aer(model, circuit, params, angles, chi_max=FULL_CHI)

    assert abs(truncated_energy - exact_energy) > 0.01
    assert abs(full_energy - exact_energy) < 1e-6


def test_mps_energy_aer_refuses_a_non_positive_chi_max():
    graph = _weighted_graph(n=5)
    model = qubo_to_ising(penalty_qubo(graph))
    circuit, params = build_qaoa_circuit(model, 1)
    with pytest.raises(ValueError, match="chi_max"):
        mps_energy_aer(model, circuit, params, [0.1, 0.2], chi_max=0)


def test_build_mps_hamiltonian_on_an_empty_ising_model_does_not_crash():
    """A degenerate but legal case (every h and J term 0) must still
    return a usable observable, not raise on an empty Pauli list."""
    graph = nx.Graph()
    graph.add_nodes_from(range(3))
    model = qubo_to_ising(penalty_qubo(graph))
    hamiltonian = build_mps_hamiltonian(model)
    assert hamiltonian.num_qubits == 3


# --- mps_qaoa_solve_qubo(engine="aer"): the solver wrapper ---


def test_engine_aer_returns_a_feasible_repaired_solution():
    graph = _weighted_graph(seed=3)
    qubo = penalty_qubo(graph)
    raw = mps_qaoa_solve_qubo(qubo, p=1, seed=3, max_evaluations=40, chi_max=16, engine="aer")
    repaired = repair_to_independent_set(graph, raw)
    assert is_independent_set(graph, repaired)


def test_engine_aer_never_beats_the_exact_optimum():
    graph = _weighted_graph(seed=4)
    qubo = penalty_qubo(graph)
    raw = mps_qaoa_solve_qubo(qubo, p=1, seed=4, max_evaluations=60, chi_max=16, engine="aer")
    repaired = repair_to_independent_set(graph, raw)
    value = total_node_weight(graph, repaired)
    optimum = total_node_weight(graph, highs_max_independent_set(graph))
    assert value <= optimum + 1e-9


def test_engine_default_is_numpy_tenpy_and_unchanged():
    """Adding engine= must not change any existing caller's default
    behaviour; skipped if TeNPy is absent, since the default route
    needs it, the only test in this file with that dependency."""
    pytest.importorskip("tenpy", reason='the tn extra is not installed (pip install -e ".[tn]")')
    graph = _weighted_graph(seed=0)
    qubo = penalty_qubo(graph)
    default = mps_qaoa_solve_qubo(qubo, p=1, seed=0, max_evaluations=30, chi_max=16)
    explicit = mps_qaoa_solve_qubo(qubo, p=1, seed=0, max_evaluations=30, chi_max=16, engine="numpy")
    assert default == explicit


def test_engine_refuses_an_unknown_value():
    graph = _weighted_graph(n=5)
    qubo = penalty_qubo(graph)
    with pytest.raises(ValueError, match="engine must be one of"):
        mps_qaoa_solve_qubo(qubo, engine="not-a-real-engine")


def test_engine_aer_still_respects_the_qubit_budget():
    graph = nx.erdos_renyi_graph(20, 0.1, seed=1)
    qubo = penalty_qubo(graph)
    with pytest.raises(SolverBudgetError):
        mps_qaoa_solve_qubo(qubo, qubit_budget=10, engine="aer")


def test_engine_aer_on_an_empty_qubo_returns_empty():
    qubo = penalty_qubo(nx.Graph())
    assert mps_qaoa_solve_qubo(qubo, engine="aer") == frozenset()


def test_engine_aer_is_deterministic_given_a_seed():
    graph = _weighted_graph(seed=5)
    qubo = penalty_qubo(graph)
    first = mps_qaoa_solve_qubo(qubo, p=1, seed=7, max_evaluations=30, chi_max=16, engine="aer")
    second = mps_qaoa_solve_qubo(qubo, p=1, seed=7, max_evaluations=30, chi_max=16, engine="aer")
    assert first == second


def test_mps_engines_constant_matches_the_actual_accepted_values():
    graph = _weighted_graph(n=5)
    qubo = penalty_qubo(graph)
    for engine in MPS_ENGINES:
        if engine == "numpy":
            pytest.importorskip("tenpy", reason='the tn extra is not installed (pip install -e ".[tn]")')
        result = mps_qaoa_solve_qubo(qubo, engine=engine, max_evaluations=15, chi_max=8)
        assert isinstance(result, frozenset)
