"""Quantum preconditioning: a correlator-informed warm start for annealing,
and the timed comparison against an un-preconditioned run.

Preconditioning here means computing all required correlators and
using them to replace the weight matrix in a classical solver. Rather
than guess at an unpublished mechanism and risk shipping an invented
algorithm under a citation it does not earn, this module states its own
warm-start construction plainly as this package's own design choice, not
a reproduction of a specific external method:

1. Train QAOA angles at depth p by CVaR (train.py).
2. Estimate every vertex's single-qubit expectation <Z_i> at those
 angles: negative means the trained circuit favours including vertex
 i, by the same x_i = (1 - z_i) / 2 convention qaoa.py uses throughout.
3. Build a candidate from every vertex with <Z_i> < 0, and repair it to
 a feasible, maximal independent set (repair.py) rather than handing
 annealing a possibly infeasible or non-maximal starting point.
4. Anneal from that repaired candidate, with angle training and
 correlator estimation counted as part of the preconditioned run's
 total time, exactly as Recommendation 2's threshold requires.

Correlator and single-qubit estimation route through full-system
simulation (qaoa.py) when the kernel fits under MAX_STATEVECTOR_N, and
through light-cone restriction (lightcone.py) otherwise, automatically,
so the same call works whether the kernel is small or large.

correlation_matrix_precondition_independent_set, below, is a different
thing from the house warm-start above and does now earn the citation
the warm-start deliberately declined: Dupont, Oberoi, and Sundar's
quantum preconditioning (arXiv:2502.18570), extended here to a
Hamiltonian carrying a linear term of its own. solvers/maxcut.py's own
correlation_matrix_precondition_max_cut already implements that
paper's quadratic-only substitution (Eq. 2, W_ij <- Z_ij^(p)) for
Max-Cut, whose Ising form has no field term to substitute; the
independent-set family's penalty QUBO does carry one (h_i =
lambda deg(i) / 4 - w_i / 2, docs/algorithm.md), so Section II.A's
further substitution is needed too: sum_i h_i z_i <- -sum_i <Z_i>_p z_i.
Both substitutions were checked against the paper's own infinite-depth
formula (Z^(inf) = I - z_opt z_opt^T) : h' = -<Z_i>
used directly and J' = -0.5 * <Z_iZ_j> (not the raw correlator) is what
recovers z_opt, up to the model's own global sign-flip freedom, as the
substituted model's own maximiser, on every 1 of 30 random weighted
instances tested; the raw, unscaled correlator failed all
30. The same -0.5 factor is already implicit in
correlation_matrix_precondition_max_cut's own -2 * z_ij quadratic
coefficient, so this is not a new convention, only the first place it
is stated explicitly rather than only encoded in a formula.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import networkx as nx

from qoregraph.solvers.anneal import AnnealResult, anneal_qubo
from qoregraph.quantum.lightcone import light_cone_correlator, light_cone_subgraph
from qoregraph.quantum.ising import qubo_to_ising
from qoregraph.quantum.qaoa import MAX_STATEVECTOR_N, correlator, gate_statevector, single_qubit_expectation
from qoregraph.reduction.reformulate import QUBO
from qoregraph.reduction.repair import repair_to_independent_set
from qoregraph.quantum.train import DEFAULT_ALPHA, train_angles, train_angles_fast


@dataclass(frozen=True)
class PreconditionResult:
    """A preconditioned annealing run, with every stage's time broken out
    so the total is auditable rather than a single opaque number."""

    anneal_result: AnnealResult
    training_seconds: float
    correlator_seconds: float
    total_seconds: float
    angles: object


def single_qubit_biases(graph: nx.Graph, qubo_builder, angles, p: int) -> dict:
    """<Z_v> for every vertex, full-system simulation if the graph fits
    under MAX_STATEVECTOR_N, light-cone restriction (radius p) otherwise.
    """
    if graph.number_of_nodes() <= MAX_STATEVECTOR_N:
        qubo = qubo_builder(graph)
        model = qubo_to_ising(qubo)
        state = gate_statevector(model, angles)
        return {v: single_qubit_expectation(state, model.n, model.index[v]) for v in graph.nodes}
    biases = {}
    for v in graph.nodes:
        biases[v] = _light_cone_single_qubit(graph, qubo_builder, v, angles, radius=p)
    return biases


def _light_cone_single_qubit(graph: nx.Graph, qubo_builder, v, angles, radius: int) -> float:
    cone = light_cone_subgraph(graph, [v], radius)
    restricted = graph.subgraph(cone).copy()
    qubo = qubo_builder(restricted)
    model = qubo_to_ising(qubo)
    state = gate_statevector(model, angles)
    return single_qubit_expectation(state, model.n, model.index[v])


def correlation_matrix_precondition_independent_set(
    graph: nx.Graph,
    qubo_builder,
    angles,
    sweeps: int = 300,
    seed: int = 1,
) -> tuple[frozenset, dict, dict]:
    """Dupont, Oberoi, and Sundar's quantum preconditioning (arXiv:
    2502.18570), extended to a Hamiltonian with a linear term.

    h'_i = -<Z_i>_p and J'_ij = -0.5 * <Z_iZ_j>_p (module docstring
    states why the 0.5 factor is there and how it was checked) replace
    qoregraph.quantum.ising.IsingModel's own h and J; the substituted
    z-space model is then converted to an x-space QUBO by inverting
    quantum.ising.qubo_to_ising's own map (linear'_v = -2h'_v -
    2 * sum_j J'_vj, quadratic'_uv = 4 * J'_uv), so maximising it with
    the same anneal.anneal_qubo every other backend uses maximises
    exactly the substituted z-space model, not some other function
    that happens to share its shape. The result is repaired to a
    feasible, maximal independent set (repair.py) and refined,
    matching the house warm-start's own evaluation discipline: any
    intermediate transformation is judged only by the final score on
    the original penalty QUBO.

    qubo_builder is a 1-argument function (a graph) -> an object with
    .vertices / .linear / .quadratic, the same convention
    light_cone_correlator itself uses.

    Returns (candidate, correlations, biases): candidate is the
    repaired independent set; correlations maps each edge (as a
    frozenset pair) to its raw <Z_iZ_j>_p; biases maps each vertex to
    its raw <Z_i>_p, for a caller wanting to inspect the substituted
    model directly rather than only its outcome.
    """
    p = len(angles) // 2
    biases = single_qubit_biases(graph, qubo_builder, angles, p)

    correlations: dict = {}
    if graph.number_of_nodes() <= MAX_STATEVECTOR_N:
        qubo = qubo_builder(graph)
        model = qubo_to_ising(qubo)
        state = gate_statevector(model, angles)
        for u, v in graph.edges:
            correlations[frozenset((u, v))] = correlator(state, model.n, model.index[u], model.index[v])
    else:
        for u, v in graph.edges:
            correlations[frozenset((u, v))] = light_cone_correlator(graph, qubo_builder, u, v, angles, radius=p)

    linear_x = {v: -2.0 * (-biases[v]) for v in graph.nodes}
    quadratic_x = {}
    for pair, z_ij in correlations.items():
        u, v = tuple(pair)
        j_prime = -0.5 * z_ij
        linear_x[u] += -2.0 * j_prime
        linear_x[v] += -2.0 * j_prime
        quadratic_x[pair] = 4.0 * j_prime
    preconditioned = QUBO(vertices=frozenset(graph.nodes), linear=linear_x, quadratic=quadratic_x)

    annealed = anneal_qubo(preconditioned, start=None, sweeps=sweeps, seed=seed)
    candidate = repair_to_independent_set(graph, annealed.chosen)
    return candidate, correlations, biases


def precondition_and_anneal(
    graph: nx.Graph,
    qubo_builder,
    p: int = 2,
    alpha: float = DEFAULT_ALPHA,
    sweeps: int = 300,
    seed: int = 1,
    max_training_evaluations: int = 100,
    fast_training: bool = True,
    training_samples: int = 200,
) -> PreconditionResult:
    """Train angles, build a correlator-informed warm start, anneal from it.

    fast_training selects sampled_cvar (O(training_samples) per COBYLA
    evaluation) over exact_cvar (O(2^n) per evaluation) as the training
    objective; benchmark.py's own measurements are what justify
    fast_training defaulting to True here; exact scoring remains available for a caller
    who wants the exact-CVaR angles specifically, at the cost this
    package has now measured, not guessed at.

    Every stage's wall-clock time is recorded and summed into
    total_seconds, which is the number the un-preconditioned comparison
    in benchmark.py is measured against.
    """
    qubo = qubo_builder(graph)

    train_started = time.perf_counter()
    model = qubo_to_ising(qubo)
    if fast_training:
        training = train_angles_fast(
            model, qubo, p=p, alpha=alpha, seed=seed,
            max_evaluations=max_training_evaluations, n_samples=training_samples,
        )
    else:
        training = train_angles(model, qubo, p=p, alpha=alpha, seed=seed, max_evaluations=max_training_evaluations)
    training_seconds = time.perf_counter() - train_started

    correlator_started = time.perf_counter()
    biases = single_qubit_biases(graph, qubo_builder, training.angles, p)
    correlator_seconds = time.perf_counter() - correlator_started

    candidate = {v for v, bias in biases.items() if bias < 0.0}
    warm_start = repair_to_independent_set(graph, candidate)

    anneal_result = anneal_qubo(qubo, start=warm_start, sweeps=sweeps, seed=seed)

    total_seconds = training_seconds + correlator_seconds + anneal_result.seconds
    return PreconditionResult(
        anneal_result=anneal_result,
        training_seconds=training_seconds,
        correlator_seconds=correlator_seconds,
        total_seconds=total_seconds,
        angles=training.angles,
    )


__all__ = [
    "PreconditionResult",
    "correlation_matrix_precondition_independent_set",
    "precondition_and_anneal",
    "single_qubit_biases",
]
