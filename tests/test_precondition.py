"""Cross-checks for preconditioning.

single_qubit_biases routes through light-cone restriction for large
graphs; that route had not been checked against full-system simulation
before this file (test_lightcone.py only checked 2-vertex correlators),
so the first block here is that check, run before anything relies on
it. The rest of the file checks precondition_and_anneal produces a
feasible result and that its reported total time is the
actual sum of its parts, not that preconditioning beats the
un-preconditioned baseline on every instance, which benchmark.py
measures here.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from qoregraph.graphs import is_independent_set, is_maximal_independent_set, total_node_weight
from qoregraph.preconditioning.precondition import (
    _light_cone_single_qubit,
    correlation_matrix_precondition_independent_set,
    precondition_and_anneal,
    single_qubit_biases,
)
from qoregraph.quantum.ising import IsingModel, qubo_to_ising
from qoregraph.quantum.qaoa import gate_statevector, single_qubit_expectation
from qoregraph.quantum.train import train_angles
from qoregraph.reduction.reformulate import QUBO, penalty_qubo


# --- single-qubit light-cone restriction, not yet checked elsewhere ---------


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("p", [1, 2, 3])
def test_single_qubit_light_cone_matches_full_system(seed, p):
    g = nx.erdos_renyi_graph(9, 0.4, seed=seed)
    rng = np.random.default_rng(seed * 10 + p)
    angles = list(rng.uniform(0, 2 * np.pi, size=2 * p))
    v = 0

    model = qubo_to_ising(penalty_qubo(g))
    state = gate_statevector(model, angles)
    full = single_qubit_expectation(state, model.n, model.index[v])

    restricted = _light_cone_single_qubit(g, penalty_qubo, v, angles, radius=p)
    assert restricted == pytest.approx(full, abs=1e-9)


def test_single_qubit_biases_full_system_matches_direct_computation():
    g = nx.erdos_renyi_graph(7, 0.4, seed=1)
    angles = [0.3, 0.5, 0.2, 0.4]
    biases = single_qubit_biases(g, penalty_qubo, angles, p=2)

    model = qubo_to_ising(penalty_qubo(g))
    state = gate_statevector(model, angles)
    for v in g.nodes:
        expected = single_qubit_expectation(state, model.n, model.index[v])
        assert biases[v] == pytest.approx(expected)


def test_single_qubit_biases_switches_to_light_cone_past_full_system_cap():
    from qoregraph.quantum.qaoa import MAX_STATEVECTOR_N

    g = nx.random_regular_graph(3, MAX_STATEVECTOR_N + 6, seed=1)
    biases = single_qubit_biases(g, penalty_qubo, [0.3, 0.5], p=1)
    assert len(biases) == g.number_of_nodes()
    for bias in biases.values():
        assert -1.0 - 1e-9 <= bias <= 1.0 + 1e-9


# --- precondition_and_anneal --------------------------------------------------


@pytest.mark.parametrize("seed", range(5))
def test_precondition_and_anneal_produces_feasible_result(seed):
    g = nx.erdos_renyi_graph(10, 0.3, seed=seed)
    result = precondition_and_anneal(g, penalty_qubo, p=2, sweeps=100, seed=seed, max_training_evaluations=50)
    assert is_independent_set(g, result.anneal_result.chosen)
    assert is_maximal_independent_set(g, result.anneal_result.chosen)


def test_precondition_total_time_sums_its_parts():
    g = nx.erdos_renyi_graph(8, 0.3, seed=2)
    result = precondition_and_anneal(g, penalty_qubo, p=2, sweeps=50, seed=1, max_training_evaluations=30)
    expected_total = result.training_seconds + result.correlator_seconds + result.anneal_result.seconds
    assert result.total_seconds == pytest.approx(expected_total)


def test_precondition_all_stage_times_are_non_negative():
    g = nx.erdos_renyi_graph(8, 0.3, seed=3)
    result = precondition_and_anneal(g, penalty_qubo, p=2, sweeps=50, seed=1, max_training_evaluations=30)
    assert result.training_seconds >= 0.0
    assert result.correlator_seconds >= 0.0
    assert result.anneal_result.seconds >= 0.0


def test_precondition_is_reproducible_under_fixed_seed():
    g = nx.erdos_renyi_graph(9, 0.3, seed=4)
    first = precondition_and_anneal(g, penalty_qubo, p=2, sweeps=80, seed=6, max_training_evaluations=40)
    second = precondition_and_anneal(g, penalty_qubo, p=2, sweeps=80, seed=6, max_training_evaluations=40)
    assert first.anneal_result.chosen == second.anneal_result.chosen


# --- correlation_matrix_precondition_independent_set: the Dupont extension --


def _brute_force_argmax_ising(model: IsingModel):
    """Independent of qaoa.py or anneal.py: direct enumeration over the
    z-space Ising model itself, the ground truth the substitution
    convention below is checked against."""
    n = model.n
    best_val, best_z = -1e18, None
    for mask in range(1 << n):
        z = [1.0 if (mask >> i) & 1 else -1.0 for i in range(n)]
        val = model.offset + sum(model.h[i] * z[i] for i in range(n))
        for (i, j), c in model.J.items():
            val += c * z[i] * z[j]
        if val > best_val:
            best_val, best_z = val, z
    return best_val, best_z


@pytest.mark.parametrize("seed", range(15))
def test_substitution_convention_recovers_z_opt_at_infinite_depth(seed):
    """The -0.5 factor on J' this module's docstring names, pinned as a
    permanent regression test: substituted directly against the
    unscaled correlator, at the paper's own infinite-depth formula
    (Z^(inf) = I - z_opt z_opt^T), the maximiser of the substituted
    model must be z_opt or its global sign-flip -z_opt. This is the
    check that ruled out the unscaled convention (30/30 failures)
    before the scaled 1 (0/30).
    """
    n = 6
    g = nx.erdos_renyi_graph(n, 0.4, seed=seed)
    if g.number_of_edges() == 0:
        pytest.skip("no edges, no quadratic term to check the convention against")
    nx.set_node_attributes(g, {v: float(1 + (v * 7 + seed) % 5) for v in g}, "weight")
    qubo = penalty_qubo(g)
    model = qubo_to_ising(qubo)
    _, z_opt = _brute_force_argmax_ising(model)

    # exact infinite-depth substitution per the paper's own formula
    z_expect_inf = list(z_opt)
    zz_inf = {(i, j): -z_opt[i] * z_opt[j] for (i, j) in model.J.keys()}

    h_prime = [-v for v in z_expect_inf]
    j_prime_scaled = {k: -0.5 * v for k, v in zz_inf.items()}
    substituted = IsingModel(vertices=model.vertices, index=model.index, h=h_prime, J=j_prime_scaled, offset=0.0)
    _, z_recovered = _brute_force_argmax_ising(substituted)

    assert z_recovered == z_opt or z_recovered == [-v for v in z_opt]


def test_xspace_conversion_maximiser_matches_the_zspace_maximiser():
    """The linear'_v = -2h' - 2*sum J', quadratic'_uv = 4*J' conversion
    this module uses to hand anneal_qubo an x-space QUBO, checked
    against directly maximising the z-space substituted model, at the
    same infinite-depth substitution as the test above."""
    g = nx.erdos_renyi_graph(6, 0.4, seed=11)
    nx.set_node_attributes(g, {v: float(1 + v % 3) for v in g}, "weight")
    qubo = penalty_qubo(g)
    model = qubo_to_ising(qubo)
    _, z_opt = _brute_force_argmax_ising(model)

    zz_inf = {(i, j): -z_opt[i] * z_opt[j] for (i, j) in model.J.keys()}
    h_prime = [-v for v in z_opt]
    j_prime = {k: -0.5 * v for k, v in zz_inf.items()}

    linear_x = {v: -2.0 * h_prime[model.index[v]] for v in model.vertices}
    quadratic_x = {}
    for (i, j), c in j_prime.items():
        u, w = model.vertices[i], model.vertices[j]
        linear_x[u] += -2.0 * c
        linear_x[w] += -2.0 * c
        quadratic_x[frozenset((u, w))] = 4.0 * c
    q = QUBO(vertices=frozenset(model.vertices), linear=linear_x, quadratic=quadratic_x)

    best_val, best_chosen = -1e18, None
    nodes = list(model.vertices)
    for mask in range(1 << len(nodes)):
        chosen = frozenset(nodes[i] for i in range(len(nodes)) if (mask >> i) & 1)
        val = q.evaluate(chosen)
        if val > best_val:
            best_val, best_chosen = val, chosen
    z_from_x = [-1.0 if v in best_chosen else 1.0 for v in model.vertices]

    assert z_from_x == list(z_opt) or z_from_x == [-v for v in z_opt]


@pytest.mark.parametrize("seed", range(5))
def test_dupont_independent_set_preconditioner_returns_feasible_candidates(seed):
    g = nx.erdos_renyi_graph(9, 0.35, seed=seed)
    nx.set_node_attributes(g, {v: float(1 + v % 4) for v in g}, "weight")
    qubo = penalty_qubo(g)
    model = qubo_to_ising(qubo)
    training = train_angles(model, qubo, p=2, max_evaluations=40)

    candidate, correlations, biases = correlation_matrix_precondition_independent_set(
        g, penalty_qubo, training.angles, sweeps=30, seed=seed
    )
    assert is_independent_set(g, candidate)
    assert is_maximal_independent_set(g, candidate)
    assert total_node_weight(g, candidate) >= 0.0
    assert set(correlations.keys()) == {frozenset(e) for e in g.edges}
    assert set(biases.keys()) == set(g.nodes)


def test_dupont_independent_set_preconditioner_does_not_crash_at_trivial_angles():
    """gamma = beta = 0 leaves the state at the uniform superposition,
    every <Z_i> and <Z_iZ_j> at 0, a degenerate (all-zero) substituted
    model; the repaired candidate must still be a valid independent
    set even though the preconditioning carried no information."""
    g = nx.erdos_renyi_graph(8, 0.3, seed=9)
    candidate, correlations, biases = correlation_matrix_precondition_independent_set(
        g, penalty_qubo, angles=[0.0, 0.0], sweeps=20, seed=1
    )
    assert is_independent_set(g, candidate)
    assert all(abs(v) < 1e-9 for v in correlations.values())
    assert all(abs(v) < 1e-9 for v in biases.values())

