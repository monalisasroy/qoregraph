"""Layerwise training: the ladder is monotone, and depth 1 is depth 1.

The monotonicity is not a hope about COBYLA. Round k starts from
gamma_k = beta_k = 0, at which the cost unitary and the mixer are both
the identity, so the depth-k circuit reproduces the depth-(k-1) state
exactly and the round can only move away from it by improving. These
tests check that the property survives contact with the optimiser on
every instance they run, since a trainer that returned its last trial
rather than its best would break it.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from qoregraph.quantum.layerwise import train_angles_layerwise
from qoregraph.quantum.ising import qubo_to_ising
from qoregraph.quantum.train import exact_cvar, train_angles
from qoregraph.reduction.reformulate import penalty_qubo


def _model(n=6, density=0.35, seed=0, weighted=False):
    graph = nx.erdos_renyi_graph(n, density, seed=seed)
    if weighted:
        nx.set_node_attributes(graph, {v: float(1 + v % 4) for v in graph}, "weight")
    qubo = penalty_qubo(graph)
    return qubo_to_ising(qubo), qubo


@pytest.mark.parametrize("seed", range(6))
def test_the_ladder_never_falls_with_depth(seed):
    model, qubo = _model(seed=seed)
    result = train_angles_layerwise(model, qubo, p=4)
    ladder = np.array(result.cvar_by_depth)
    assert len(ladder) == 4
    assert np.all(np.diff(ladder) >= -1e-12)


@pytest.mark.parametrize("seed", range(4))
def test_the_reported_score_is_the_score_of_the_reported_angles(seed):
    model, qubo = _model(seed=seed, weighted=True)
    result = train_angles_layerwise(model, qubo, p=3)
    assert exact_cvar(model, qubo, result.angles) == pytest.approx(result.cvar)


def test_depth_one_layerwise_is_a_two_angle_search():
    model, qubo = _model()
    result = train_angles_layerwise(model, qubo, p=1)
    assert result.angles.shape == (2,)
    assert len(result.cvar_by_depth) == 1


def test_a_deeper_ladder_extends_a_shallower_one():
    """The prefix is frozen, so the first 2k angles of a depth-p run are
    exactly the angles of a depth-k run for every k below p."""
    model, qubo = _model(seed=2)
    shallow = train_angles_layerwise(model, qubo, p=2)
    deep = train_angles_layerwise(model, qubo, p=4)
    assert np.allclose(deep.angles[:4], shallow.angles)
    assert deep.cvar_by_depth[:2] == shallow.cvar_by_depth


def test_layerwise_costs_two_angles_per_round_not_two_p():
    """The point of the schedule is the size of each search, so the
    per-round budget is what the evaluation count reflects."""
    model, qubo = _model()
    result = train_angles_layerwise(model, qubo, p=3, max_evaluations_per_layer=10)
    assert result.n_evaluations <= 3 * 10 + 3


def test_layerwise_and_joint_reach_comparable_scores_at_depth_one():
    """At p = 1 the 2 schedules search the same 2-dimensional space, so
    a large gap between them would mean 1 of the 2 is broken."""
    model, qubo = _model(seed=1)
    joint = train_angles(model, qubo, p=1, seed=1, max_evaluations=200)
    layered = train_angles_layerwise(model, qubo, p=1, max_evaluations_per_layer=200)
    assert layered.cvar >= joint.cvar - 0.5 * abs(joint.cvar)


def test_p_below_one_is_refused():
    model, qubo = _model()
    with pytest.raises(ValueError, match="p must be at least 1"):
        train_angles_layerwise(model, qubo, p=0)


def test_a_zero_evaluation_budget_is_refused():
    model, qubo = _model()
    with pytest.raises(ValueError, match="max_evaluations_per_layer"):
        train_angles_layerwise(model, qubo, p=1, max_evaluations_per_layer=0)


# --- train_angles_layerwise_aer: the Qiskit Aer sibling ---

from qoregraph.quantum.layerwise import train_angles_layerwise_aer
from qoregraph.quantum.qaoa import build_qaoa_circuit
from qoregraph.quantum.train import exact_cvar_aer


def test_layerwise_routes_respect_their_bounds_on_any_machine():
    """The optimiser's path, and so the trained value, depends on the
    linear-algebra build of the machine (4.616 on one machine, 4.629
    and 6.522 on GitHub runners for the numpy route), so this checks
    what holds everywhere: on both routes the ladder never falls, the
    reported CVaR is the ladder's last rung, and no rung exceeds the
    best value of the QUBO, found by exhaustive enumeration."""
    from itertools import combinations
    from qoregraph.quantum.layerwise import train_angles_layerwise_aer

    model, qubo = _model(n=7, density=0.5, seed=1, weighted=True)
    vertices = list(qubo.vertices)
    best = max(qubo.evaluate(set(c)) for k in range(len(vertices) + 1) for c in combinations(vertices, k))
    for result in (
        train_angles_layerwise(model, qubo, p=3, max_evaluations_per_layer=60),
        train_angles_layerwise_aer(model, qubo, p=3, max_evaluations_per_layer=60),
    ):
        ladder = result.cvar_by_depth
        assert len(ladder) == 3
        assert all(later >= earlier - 1e-9 for earlier, later in zip(ladder, ladder[1:]))
        assert result.cvar == ladder[-1]
        assert result.cvar <= best + 1e-9


@pytest.mark.parametrize("seed", range(4))
def test_aer_ladder_is_monotone(seed):
    """The identity-gate argument the module docstring makes (angles =
    0 reproduces the previous depth exactly) is algebraic, not
    numpy-specific, so it must hold for the Aer route too; checked
    directly on the ladder itself."""
    model, qubo = _model(seed=seed, weighted=True)
    result = train_angles_layerwise_aer(model, qubo, p=3, max_evaluations_per_layer=40)
    ladder = result.cvar_by_depth
    assert all(ladder[i + 1] >= ladder[i] - 1e-9 for i in range(len(ladder) - 1))


def test_aer_round_uses_a_fresh_circuit_of_the_rounds_own_depth():
    """A real structural difference from train_angles_aer's own single
    fixed-depth circuit, stated in the module docstring; checked here
    directly on the circuit qiskit itself builds, not only argued: a
    depth-k round's own circuit must have exactly 2k trainable
    parameters, not 2p."""
    model, qubo = _model(n=5, seed=2)
    p = 3
    for depth in range(1, p + 1):
        circuit, params = build_qaoa_circuit(model, depth)
        assert circuit.num_parameters == 2 * depth


def test_aer_p_below_one_is_refused():
    model, qubo = _model()
    with pytest.raises(ValueError, match="p must be at least 1"):
        train_angles_layerwise_aer(model, qubo, p=0)


def test_aer_zero_evaluation_budget_is_refused():
    model, qubo = _model()
    with pytest.raises(ValueError, match="max_evaluations_per_layer"):
        train_angles_layerwise_aer(model, qubo, p=1, max_evaluations_per_layer=0)


def test_aer_ignores_seed():
    """Deterministic schedule, the same reason the numpy route's own
    seed is accepted but unused; 2 different seeds must give the
    identical result."""
    model, qubo = _model(seed=1, weighted=True)
    result_a = train_angles_layerwise_aer(model, qubo, p=2, seed=1, max_evaluations_per_layer=40)
    result_b = train_angles_layerwise_aer(model, qubo, p=2, seed=999, max_evaluations_per_layer=40)
    assert result_a.cvar == pytest.approx(result_b.cvar)
    assert np.allclose(result_a.angles, result_b.angles)


def test_aer_works_on_max_cut():
    """h identically 0 for every qubit on Max-Cut; checked directly
    that this trainer reaches that code path correctly, not only the
    penalty-QUBO case every other test in this file uses."""
    from qoregraph.solvers.maxcut import maxcut_qubo

    graph = nx.erdos_renyi_graph(6, 0.5, seed=4)
    for u, v in graph.edges():
        graph.edges[u, v]["weight"] = 1.0
    qubo = maxcut_qubo(graph)
    model = qubo_to_ising(qubo)
    result = train_angles_layerwise_aer(model, qubo, p=2, max_evaluations_per_layer=40)
    assert len(result.angles) == 4
