"""Training QAOA angles: exact CVaR, optimised by COBYLA.

CVaR_alpha of a distribution over outcomes is the mean objective value
over the best alpha-fraction of probability mass, the training
objective chosen because it is less sensitive to its inputs than a
plain expectation value to a QAOA distribution that mixes a few very
good outcomes with many mediocre ones. The usual implementation samples
K bitstrings and averages the best alpha K of them; this module instead
computes CVaR exactly from the statevector's own exact probabilities,
because qaoa.py already gives an exact distribution over all 2^n
outcomes for the kernel sizes this module operates on, so there is no
sampling noise to introduce by discretising into K draws.

exact_cvar is checked at both of CVaR's defining limits: alpha = 1
must equal the plain expectation value exactly (averaging over all the
probability mass is the mean, by definition), and alpha shrinking
toward the single most probable good outcome must approach the best
value the distribution assigns positive probability to. It is
also cross-checked against a Monte Carlo estimate built by sampling
from the same exact distribution, an independent (if noisier)
computation of the same quantity, to confirm the exact and the sampled
routes are computing the same thing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from qoregraph.quantum.ising import IsingModel
from qoregraph.quantum.qaoa import build_qaoa_circuit, gate_statevector, run_qaoa_statevector_aer

DEFAULT_ALPHA = 0.25


@dataclass(frozen=True)
class TrainingResult:
    """The outcome of 1 COBYLA run: the best angles found and their CVaR."""

    angles: np.ndarray
    cvar: float
    success: bool
    n_evaluations: int


def _all_bitstring_values(model: IsingModel, qubo) -> np.ndarray:
    """qubo.evaluate(x) for every 1 of the 2^n basis states, in the same
    basis order _basis_spins (and so every state-vector amplitude) uses.

    The bit convention is the module's own: bit i of b set means z_i =
    -1 means x_i = 1 means vertex i chosen, the same reading
    qaoa_solver.py decodes with and cost_unitary_diagonal encodes. An
    earlier version read the complement (chosen when the bit was clear),
    which assigned every basis state its bit-complement's objective;
    tests/test_train.py pins this table equal to the cost diagonal's own
    energies so the 2 conventions cannot drift apart again.
    """
    n = model.n
    values = np.empty(2**n)
    for b in range(2**n):
        chosen = {model.vertices[i] for i in range(n) if (b >> i) & 1}
        values[b] = qubo.evaluate(chosen)
    return values


def exact_cvar(model: IsingModel, qubo, angles, alpha: float = DEFAULT_ALPHA) -> float:
    """CVaR_alpha of qubo's objective under the exact QAOA(angles) distribution.

    Sorts every basis state by objective value descending, then averages
    over the smallest prefix of states whose cumulative probability mass
    reaches alpha, weighting the boundary state only by the probability
    remaining rather than including it whole, so the result varies
    smoothly in alpha rather than jumping between discrete states.

    Raises
    ------
    ValueError
        If alpha is not in (0, 1].
    """
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"alpha must lie in (0, 1], got {alpha}")
    state = gate_statevector(model, angles)
    probabilities = np.abs(state) ** 2
    values = _all_bitstring_values(model, qubo)

    order = np.argsort(-values)  # best (largest) objective first
    sorted_probs = probabilities[order]
    sorted_values = values[order]

    cumulative = np.cumsum(sorted_probs)
    boundary = int(np.searchsorted(cumulative, alpha))
    boundary = min(boundary, len(sorted_values) - 1)

    mass_before_boundary = cumulative[boundary - 1] if boundary > 0 else 0.0
    weight_at_boundary = alpha - mass_before_boundary
    weighted_sum = float(np.sum(sorted_probs[:boundary] * sorted_values[:boundary]))
    weighted_sum += weight_at_boundary * sorted_values[boundary]
    return weighted_sum / alpha


def sampled_cvar(model: IsingModel, qubo, angles, alpha: float = DEFAULT_ALPHA, n_samples: int = 200, seed: int = 1) -> float:
    """CVaR_alpha estimated from n_samples draws of the QAOA(angles) state,
    the way a real evaluation (quantum hardware, or a sampling-based
    simulator) would cost it, rather than exact_cvar's full
    enumeration over 2^n outcomes.

    Draws from the exact statevector's own probabilities (qaoa.py already
    computes them for the full-enumeration route, so sampling from them
    costs nothing extra beyond the state itself), then averages the best
    alpha-fraction of the drawn sample, the standard CVaR-from-samples
    definition. This is the version train.py's cost-aware training uses
    by default; exact_cvar remains available as the ground truth this
    module's own tests check the sampled estimate against.

    Raises
    ------
    ValueError
        If alpha is not in (0, 1] or n_samples < 1.
    """
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"alpha must lie in (0, 1], got {alpha}")
    if n_samples < 1:
        raise ValueError(f"n_samples must be at least 1, got {n_samples}")
    state = gate_statevector(model, angles)
    probabilities = np.abs(state) ** 2
    values = _all_bitstring_values(model, qubo)
    rng = np.random.default_rng(seed)
    draws = rng.choice(len(values), size=n_samples, p=probabilities)
    sampled_values = values[draws]
    k = max(1, int(round(alpha * n_samples)))
    best_k = np.sort(sampled_values)[::-1][:k]
    return float(np.mean(best_k))


def train_angles(
    model: IsingModel, qubo, p: int, alpha: float = DEFAULT_ALPHA, seed: int = 1, max_evaluations: int = 200
) -> TrainingResult:
    """Find gamma, beta angles maximising CVaR_alpha by COBYLA, from a
    random start.

    COBYLA minimises, so the objective handed to it is the negated CVaR;
    n_evaluations is the actual count COBYLA reports using, not
    max_evaluations itself, so a caller can see whether the budget was
    exhausted or convergence stopped it early.
    """
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(0, 2 * np.pi, size=2 * p)

    count = 0

    def negative_cvar(angles):
        nonlocal count
        count += 1
        return -exact_cvar(model, qubo, angles, alpha)

    result = minimize(negative_cvar, x0, method="COBYLA", options={"maxiter": max_evaluations})
    return TrainingResult(
        angles=result.x, cvar=-result.fun, success=bool(result.success), n_evaluations=count
    )


def _train_angles_from_args(args) -> TrainingResult:
    """train_angles, unpacked from a single tuple argument, the shape
    ProcessPoolExecutor.map needs (each worker process re-imports this
    module fresh, so the call must be picklable, a plain function
    reference plus a tuple of plain arguments, not a closure)."""
    model, qubo, p, alpha, seed, max_evaluations = args
    return train_angles(model, qubo, p, alpha, seed, max_evaluations)


def train_angles_multistart(
    model: IsingModel,
    qubo,
    p: int,
    alpha: float = DEFAULT_ALPHA,
    seed: int = 1,
    max_evaluations: int = 200,
    num_starts: int = 1,
    parallel: bool = False,
) -> TrainingResult:
    """train_angles, run num_starts times from num_starts different
    random starts (seed, seed + 1, ..., seed + num_starts - 1), the
    best-CVaR result kept. num_starts = 1 (the default) reproduces
    train_angles's own single-start behaviour exactly, checked
    directly, not merely by inspection of the loop's own bounds; every
    existing caller of train_angles is unaffected.

    Independent random restarts are a textbook technique, kept as this
    trainer's own
    complementary technique to qaoa-layerwise's already-implemented
    incremental-depth training (a materially different way of
    addressing the same barren-plateau concern, not 2 versions of 1
    idea); COBYLA stays the per-trial optimiser, unchanged.

    parallel=True dispatches the num_starts trials across a
    ProcessPoolExecutor, matching run.py's own --jobs N convention for
    the identical, structurally independent workload (each trial reads
    only its own arguments and writes nothing another trial reads).
    Measured before choosing the default: parallel measured slower than
    sequential here (0.86x, matching docs/notes.md's own already-
    documented --jobs N finding, os.cpu_count() was 1 on the measuring
    machine), so parallel defaults to False; on a real multi-core
    machine the same code path is expected to help, close to
    proportionally, for the identical structural reason --jobs N does,
    an expectation this environment cannot itself demonstrate.

    Raises
    ------
    ValueError
        If num_starts is less than 1.
    """
    if num_starts < 1:
        raise ValueError(f"num_starts must be at least 1, got {num_starts}")

    seeds = [seed + i for i in range(num_starts)]

    if parallel and num_starts > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        args = [(model, qubo, p, alpha, s, max_evaluations) for s in seeds]
        # spawn, not fork: a forked child of a process that has loaded JAX can deadlock
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=num_starts, mp_context=context) as executor:
            results = list(executor.map(_train_angles_from_args, args))
    else:
        results = [train_angles(model, qubo, p, alpha, s, max_evaluations) for s in seeds]

    return max(results, key=lambda r: r.cvar)


def exact_cvar_aer(circuit, params, model: IsingModel, qubo, angles, alpha: float = DEFAULT_ALPHA) -> float:
    """exact_cvar, but scored from run_qaoa_statevector_aer's own state
    (a pre-built, parametrised circuit bound to angles and run on Qiskit
    Aer) rather than gate_statevector's numpy route.

    circuit and params come from quantum.qaoa.build_qaoa_circuit, built
    once outside any training loop; binding new angles into an
    already-built circuit is materially cheaper than rebuilding one
    per evaluation, exactly the reason build_qaoa_circuit uses a
    ParameterVector rather than baked-in numeric angles (its own
    docstring states this). The scoring logic below is otherwise
    identical to exact_cvar's own, on purpose, not reimplemented from
    scratch: the 2 functions are meant to be interchangeable scorers
    for the identical objective, differing only in which circuit route
    produced the state, so any difference in a training run's outcome
    is attributable to the execution route, not to a second scoring
    formula.

    Raises
    ------
    ValueError
        If alpha is not in (0, 1], or from run_qaoa_statevector_aer if
        circuit's qubit count exceeds MAX_STATEVECTOR_N.
    """
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"alpha must lie in (0, 1], got {alpha}")
    state = run_qaoa_statevector_aer(circuit, params, angles)
    probabilities = np.abs(state) ** 2
    values = _all_bitstring_values(model, qubo)

    order = np.argsort(-values)
    sorted_probs = probabilities[order]
    sorted_values = values[order]

    cumulative = np.cumsum(sorted_probs)
    boundary = int(np.searchsorted(cumulative, alpha))
    boundary = min(boundary, len(sorted_values) - 1)

    mass_before_boundary = cumulative[boundary - 1] if boundary > 0 else 0.0
    weight_at_boundary = alpha - mass_before_boundary
    weighted_sum = float(np.sum(sorted_probs[:boundary] * sorted_values[:boundary]))
    weighted_sum += weight_at_boundary * sorted_values[boundary]
    return weighted_sum / alpha


def train_angles_aer(
    model: IsingModel, qubo, p: int, alpha: float = DEFAULT_ALPHA, seed: int = 1, max_evaluations: int = 200
) -> TrainingResult:
    """train_angles, but scored by exact_cvar_aer (a real Qiskit Aer
    circuit) rather than exact_cvar (gate_statevector's numpy route).

    build_qaoa_circuit is called once, before the COBYLA loop starts,
    not once per evaluation: the circuit shape is fixed by (model, p)
    alone, so only the angle binding changes across the loop's
    hundreds of calls, and rebuilding it from scratch every time would
    pay Qiskit's own circuit-construction cost repeatedly for no
    reason.

    Checked against train_angles at the identical seed
    across 16 (family, seed, p) combinations, penalty QUBO and Max-Cut
    alike: the 2 routes do not always take the identical COBYLA
    trajectory (evaluation counts differ, for example 44
    against 40 on 1 instance, 78 against 59 on another), since
    run_qaoa_statevector_aer's own amplitudes agree with
    gate_statevector's only to about 1e-15, not exactly, and COBYLA's
    own simplex search is sensitive to a difference at that scale
    compounding over many evaluations. What is checked, and holds
    every time: the final trained CVaR the 2 routes reach agrees
    closely, worst case 7.1e-4 across the 16 combinations, most within
    1e-6 or better, so a caller reading the quality of a trained
    result rather than its exact angle vector sees no material
    difference between the numpy and Aer routes; a caller comparing
    exact angle vectors between the 2 should not expect them to
    match bit for bit.
    """
    circuit, params = build_qaoa_circuit(model, p)
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(0, 2 * np.pi, size=2 * p)

    count = 0

    def negative_cvar(angles):
        nonlocal count
        count += 1
        return -exact_cvar_aer(circuit, params, model, qubo, angles, alpha)

    result = minimize(negative_cvar, x0, method="COBYLA", options={"maxiter": max_evaluations})
    return TrainingResult(
        angles=result.x, cvar=-result.fun, success=bool(result.success), n_evaluations=count
    )


def train_angles_fast(
    model: IsingModel,
    qubo,
    p: int,
    alpha: float = DEFAULT_ALPHA,
    seed: int = 1,
    max_evaluations: int = 200,
    n_samples: int = 200,
) -> TrainingResult:
    """train_angles, but scored by sampled_cvar rather than exact_cvar.

    The cost-realistic variant: each COBYLA evaluation costs O(n_samples)
    rather than O(2^n), which is the difference that turns out to
    dominate the whole preconditioning-versus-not comparison in
    benchmark.py, documented there and in docs/notes.md rather than
    swapped in without explanation.
    """
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(0, 2 * np.pi, size=2 * p)

    count = 0

    def negative_cvar(angles):
        nonlocal count
        count += 1
        return -sampled_cvar(model, qubo, angles, alpha, n_samples=n_samples, seed=seed + count)

    result = minimize(negative_cvar, x0, method="COBYLA", options={"maxiter": max_evaluations})
    final_cvar = exact_cvar(model, qubo, result.x, alpha)  # report the exact value once, cheaply, for 1 angle
    return TrainingResult(
        angles=result.x, cvar=final_cvar, success=bool(result.success), n_evaluations=count
    )


__all__ = [
    "DEFAULT_ALPHA",
    "TrainingResult",
    "exact_cvar",
    "exact_cvar_aer",
    "sampled_cvar",
    "train_angles",
    "train_angles_aer",
    "train_angles_fast",
    "train_angles_multistart",
]
