"""Cross-checks for the qaoa-mps backend (quantum/mps.py,
solvers/mps_solver.py, TeNPy).

The load-bearing checks: at full bond dimension the MPS route is the
exact state, so it is pinned against the independently built statevector
routes in qaoa.py, amplitude by amplitude and observable by observable,
before anything below full bond dimension is interpreted; the basis
convention (site q is qubit q, local index 1 means vertex chosen) is
checked against the package's own ground truth, qaoa._basis_spins;
truncation is checked to be a real approximation
(a chi cap changes the state and the reported truncation weight is
positive); and the solver
wrapper is held to the same contract every backend meets (budget
refusal, determinism under a seed, feasibility after repair, the empty
graph).

The whole module skips when TeNPy is not installed, the same pattern the
PI-GNN suite uses for torch, so a plain install never fails on an
optional extra.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

tenpy = pytest.importorskip("tenpy", reason='the tn extra is not installed (pip install -e ".[tn]")')

from qoregraph.quantum.mps import (
    MPSState,
    mps_correlator,
    mps_energy,
    mps_qaoa_state,
    mps_sample_bitstrings,
    mps_single_qubit_expectation,
)
from qoregraph.quantum.ising import qubo_to_ising
from qoregraph.quantum.qaoa import (
    correlator,
    gate_statevector,
    single_qubit_expectation,
)
from qoregraph.reduction.reformulate import reformulate
from qoregraph.reduction.repair import repair_to_independent_set
from qoregraph.solvers.dispatch import solve_independent_set, solve_max_cut_side
from qoregraph.solvers.mps_solver import mps_qaoa_solve_qubo
from qoregraph.solvers.qaoa_solver import SolverBudgetError


def _graph(n: int, p: float = 0.4, seed: int = 0) -> nx.Graph:
    return nx.erdos_renyi_graph(n, p, seed=seed)


def _full_vector(state: MPSState, n: int) -> np.ndarray:
    """The MPS as a flat statevector in the package's own basis order,
    for comparison against qaoa.py at small n only.

    TeNPy's get_theta returns legs (vL, p0, ..., p_{n-1}, vR) with p0
    slowest; the package's flat index has qubit 0 slowest under
    numpy's C-order reshape as well, but with the opposite bit reading,
    so the axes are reversed here. The overlap test below is what makes
    this transpose a checked fact rather than an assumption.
    """
    theta = state.psi.get_theta(0, n).to_ndarray().reshape((2,) * n)
    return theta.transpose(*reversed(range(n))).reshape(-1)


# --- full bond dimension equals the exact statevector ---


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_full_chi_state_equals_the_exact_statevector(seed):
    g = _graph(5, p=0.6, seed=seed)
    model = qubo_to_ising(reformulate(g, "penalty"))
    rng = np.random.default_rng(seed)
    angles = rng.uniform(0.0, 2.0 * np.pi, size=4)
    exact = gate_statevector(model, angles)
    state = mps_qaoa_state(model, angles, chi_max=64)
    overlap = abs(np.vdot(_full_vector(state, model.n), exact))
    assert overlap == pytest.approx(1.0, abs=1e-10)
    assert state.truncation_error == pytest.approx(0.0, abs=1e-20)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_full_chi_observables_match_the_exact_routes(seed):
    g = _graph(6, p=0.5, seed=seed)
    model = qubo_to_ising(reformulate(g, "penalty"))
    rng = np.random.default_rng(10 + seed)
    angles = rng.uniform(0.0, 2.0 * np.pi, size=2)
    exact = gate_statevector(model, angles)
    state = mps_qaoa_state(model, angles, chi_max=64)
    for qubit in range(model.n):
        assert mps_single_qubit_expectation(state, qubit) == pytest.approx(
            single_qubit_expectation(exact, model.n, qubit), abs=1e-10
        )
    for i in range(model.n):
        for j in range(i, model.n):
            assert mps_correlator(state, i, j) == pytest.approx(
                correlator(exact, model.n, i, j), abs=1e-10
            )


@pytest.mark.parametrize("seed", [0, 1])
def test_full_chi_energy_matches_the_exact_distribution(seed):
    from qoregraph.quantum.qaoa import _basis_spins

    g = _graph(6, p=0.5, seed=seed)
    model = qubo_to_ising(reformulate(g, "penalty"))
    rng = np.random.default_rng(20 + seed)
    angles = rng.uniform(0.0, 2.0 * np.pi, size=2)
    exact = gate_statevector(model, angles)
    z = _basis_spins(model.n)
    energies = model.offset + z @ model.h
    for (i, j), coupling in model.J.items():
        energies = energies + coupling * z[:, i] * z[:, j]
    exact_energy = float(np.real(np.sum(np.abs(exact) ** 2 * energies)))
    state = mps_qaoa_state(model, angles, chi_max=64)
    assert mps_energy(model, state) == pytest.approx(exact_energy, abs=1e-10)


# --- basis convention against the package's own ground truth ---


def test_two_qubit_worked_case_pins_the_bit_convention():
    """A single edge, hand-checkable angles: the sampled local index 1
    must mean the same thing as bit set in the package's flat index,
    which _basis_spins defines as z = -1 and the Ising substitution
    defines as x = 1, vertex chosen."""
    g = nx.Graph()
    g.add_edge(0, 1)
    qubo = reformulate(g, "penalty")
    model = qubo_to_ising(qubo)
    angles = np.array([0.7, 0.3])
    exact = gate_statevector(model, angles)
    state = mps_qaoa_state(model, angles, chi_max=4)
    np.testing.assert_allclose(
        np.abs(_full_vector(state, 2)) ** 2, np.abs(exact) ** 2, atol=1e-12
    )
    indices = mps_sample_bitstrings(state, n_samples=200, seed=5)
    empirical = np.bincount(indices, minlength=4) / 200.0
    exact_probabilities = np.abs(exact) ** 2
    assert np.max(np.abs(empirical - exact_probabilities)) < 0.12


# --- truncation is a real, reported approximation ---


def test_a_chi_cap_truncates_and_reports_it():
    g = _graph(8, p=0.6, seed=3)
    model = qubo_to_ising(reformulate(g, "penalty"))
    angles = np.array([0.9, 0.4])
    full = mps_qaoa_state(model, angles, chi_max=64)
    capped = mps_qaoa_state(model, angles, chi_max=2)
    assert capped.truncation_error > 0.0
    assert capped.max_bond_dimension <= 2
    assert mps_energy(model, capped) != pytest.approx(mps_energy(model, full), abs=1e-6)


def test_input_validation_names_the_offending_value():
    g = _graph(4, seed=1)
    model = qubo_to_ising(reformulate(g, "penalty"))
    with pytest.raises(ValueError, match="chi_max"):
        mps_qaoa_state(model, [0.1, 0.2], chi_max=0)
    with pytest.raises(ValueError, match="alternate"):
        mps_qaoa_state(model, [0.1, 0.2, 0.3], chi_max=4)
    state = mps_qaoa_state(model, [0.1, 0.2], chi_max=4)
    with pytest.raises(ValueError, match="n_samples"):
        mps_sample_bitstrings(state, n_samples=0, seed=1)


# --- the solver contract every backend meets ---


def test_mps_solver_refuses_an_input_above_the_qubit_budget():
    qubo = reformulate(_graph(12, seed=2), "penalty")
    with pytest.raises(SolverBudgetError, match="qaoa-mps"):
        mps_qaoa_solve_qubo(qubo, seed=1, qubit_budget=8)


def test_mps_solver_is_deterministic_given_a_seed():
    graph = _graph(7, seed=4)
    first = solve_independent_set(graph, "qaoa-mps", seed=3, qubit_budget=16)
    second = solve_independent_set(graph, "qaoa-mps", seed=3, qubit_budget=16)
    assert first == second


def test_mps_solver_repaired_answer_is_feasible_and_bounded_by_the_optimum():
    from qoregraph.graphs import is_independent_set
    from qoregraph.solvers.exact import exact_max_independent_set

    graph = _graph(9, seed=5)
    raw = solve_independent_set(graph, "qaoa-mps", seed=1, qubit_budget=16)
    repaired = repair_to_independent_set(graph, raw)
    assert is_independent_set(graph, repaired)
    assert len(repaired) <= exact_max_independent_set(graph).value


def test_mps_solver_serves_max_cut_through_the_dispatcher():
    graph = _graph(6, p=0.5, seed=6)
    side = solve_max_cut_side(graph, "qaoa-mps", seed=1, qubit_budget=16)
    assert side <= set(graph.nodes)


def test_mps_solver_empty_graph_returns_the_empty_set():
    assert mps_qaoa_solve_qubo(reformulate(nx.Graph(), "penalty"), seed=1) == frozenset()


def test_mps_solver_rejects_bad_parameters():
    qubo = reformulate(_graph(4, seed=7), "penalty")
    with pytest.raises(ValueError, match="p must"):
        mps_qaoa_solve_qubo(qubo, seed=1, p=0)
    with pytest.raises(ValueError, match="max_evaluations"):
        mps_qaoa_solve_qubo(qubo, seed=1, max_evaluations=0)
