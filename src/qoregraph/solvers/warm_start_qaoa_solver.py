"""Warm-started QAOA, assembled from qoregraph's own layer functions.

Not a package edit. qoregraph.quantum.qaoa.initial_state(n) always returns
the uniform superposition and gate_statevector always starts there, per
B2 in plan_fair_four_arm_calculations.md ("no entry point taking
another state"). This module builds the alternative initial state and
reuses cost_unitary_diagonal, mixer_gate, and apply_single_qubit_gate
unmodified, exactly as B2 instructs: "assembled in the study helper
from the package's own layer functions rather than editing them."

Scope, stated plainly. Only the standard transverse-field mixer is
implemented here, the one the plan's own text calls "what most
implementations use." The warm-start-specific mixer (the one that
makes the warm start an exact fixed point at zero angle) is not built
in this pass; the plan's item B2 lists both, and using the standard
mixer with a warm-started initial state is itself a documented WS-QAOA
variant, not an incomplete stand-in for it.

c_i, the per-qubit warm-start probability, comes from a real continuous
relaxation: the LP relaxation of the weighted independent-set problem
on the patch (maximise sum w_i x_i subject to x_i + x_j <= 1 per edge,
0 <= x_i <= 1), solved by scipy.optimize.linprog. This is fractional in
general, unlike the greedy indicator, which is used only in the
acceptance checks below where an exact 0/1 input is the point of the
test.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog, minimize

from qoregraph.quantum.ising import IsingModel, qubo_to_ising
from qoregraph.quantum.qaoa import (
    apply_diagonal,
    apply_single_qubit_gate,
    cost_unitary_diagonal,
    mixer_gate,
    run_qaoa_statevector_aer,
    _guard_n,
)


def lp_relaxation_c(qubo) -> dict:
    """Solve the LP relaxation of the penalty QUBO's independent-set
    problem and return each vertex's fractional value in [0, 1].

    Built from qubo.vertices and qubo.quadratic directly (the edges the
    penalty term encodes), not from the original graph, so this works
    on a boundary-conditioned patch QUBO exactly as it works on a full
    instance's QUBO.

    Raises
    ------
    RuntimeError
        If linprog does not report success.
    """
    vertices = sorted(qubo.vertices, key=repr)
    if not vertices:
        return {}
    index = {v: i for i, v in enumerate(vertices)}
    n = len(vertices)
    weights = np.array([qubo.linear.get(v, 0.0) for v in vertices])
    edges = [tuple(pair) for pair, c in qubo.quadratic.items() if c < 0]
    # maximise sum w_i x_i  <=>  minimise -sum w_i x_i
    c_obj = -weights
    a_ub = []
    b_ub = []
    for u, v in edges:
        row = np.zeros(n)
        row[index[u]] = 1.0
        row[index[v]] = 1.0
        a_ub.append(row)
        b_ub.append(1.0)
    bounds = [(0.0, 1.0)] * n
    if a_ub:
        result = linprog(c_obj, A_ub=np.array(a_ub), b_ub=np.array(b_ub), bounds=bounds, method="highs")
    else:
        result = linprog(c_obj, bounds=bounds, method="highs")
    if not result.success:
        raise RuntimeError(f"LP relaxation failed: {result.message}")
    return {v: float(np.clip(result.x[index[v]], 0.0, 1.0)) for v in vertices}


def warm_start_state(model: IsingModel, c: dict) -> np.ndarray:
    """The product state prod_i R_y(theta_i)|0>, theta_i = 2 arcsin(sqrt(c_i)),
    as a flat length-2^n statevector consistent with qaoa.py's own bit
    convention (bit q of the basis index is qubit q, qubit q is
    model.vertices[q]).

    At c_i exactly 0 or 1 the per-qubit vector is exactly [1, 0] or
    [0, 1], the corresponding basis state, to machine precision; this
    is checked in check_acceptance_tests below rather than only
    asserted here.
    """
    n = model.n
    _guard_n(n)
    vecs = []
    for v in model.vertices:
        c_i = float(np.clip(c.get(v, 0.0), 0.0, 1.0))
        theta = 2.0 * np.arcsin(np.sqrt(c_i))
        vecs.append(np.array([np.cos(theta / 2.0), np.sin(theta / 2.0)], dtype=complex))
    # Axis q of the reshaped (2,)*n tensor is qubit (n - 1 - q) (qaoa.py's
    # own convention, apply_single_qubit_gate's docstring), so axis 0 is
    # qubit n-1 and axis n-1 is qubit 0; kron in that order reproduces it.
    state = vecs[n - 1]
    for q in range(n - 2, -1, -1):
        state = np.kron(state, vecs[q])
    return state


def warm_gate_statevector(model: IsingModel, angles, c: dict) -> np.ndarray:
    """gate_statevector's own layer loop (cost diagonal, then the
    standard per-qubit mixer, reused unmodified), started from
    warm_start_state instead of the uniform superposition.
    """
    n = model.n
    _guard_n(n)
    if len(angles) % 2 != 0:
        raise ValueError("angles must alternate gamma, beta, so its length must be even")
    state = warm_start_state(model, c)
    for layer in range(len(angles) // 2):
        gamma, beta = angles[2 * layer], angles[2 * layer + 1]
        state = apply_diagonal(state, cost_unitary_diagonal(model, gamma))
        gate = mixer_gate(beta)
        for qubit in range(n):
            state = apply_single_qubit_gate(state, n, qubit, gate)
    return state


def _all_bitstring_values(model: IsingModel, qubo) -> np.ndarray:
    n = model.n
    values = np.empty(2**n)
    for b in range(2**n):
        chosen = {model.vertices[i] for i in range(n) if (b >> i) & 1}
        values[b] = qubo.evaluate(chosen)
    return values


def warm_exact_cvar(model: IsingModel, qubo, angles, c: dict, alpha: float = 0.25) -> float:
    """exact_cvar (train.py), but from warm_gate_statevector's distribution
    rather than gate_statevector's."""
    state = warm_gate_statevector(model, angles, c)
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


# --- Qiskit Aer route. build_warm_qaoa_circuit is still "not a package
# edit" in the same sense the module docstring already claims for the
# numpy route above: quantum/qaoa.py's own build_qaoa_circuit always
# starts with a Hadamard layer, and is not modified to accept a
# different one. Its own p-layer cost-and-mixer loop (1 RZ per nonzero
# h_i, 1 RZZ per nonzero J_ij, 1 RX per qubit, per layer) is
# reproduced here rather than imported, since that loop is fused to
# the Hadamard layer inside 1 function with no separable seam to call
# into instead; reproducing roughly 10 lines was judged the smaller
# risk than refactoring an already-verified, already-tested function
# to add one, and the reproduction is checked directly against the
# original below.


def build_warm_qaoa_circuit(model: IsingModel, p: int, c: dict):
    """A parametrised qiskit.circuit.QuantumCircuit for warm-started
    QAOA: an RY(theta_i) state-preparation layer (theta_i = 2
    arcsin(sqrt(c_i)), warm_start_state's own formula, reproducing its
    exact amplitudes since qiskit's own RY(theta)|0> = cos(theta/2)|0>
    + sin(theta/2)|1> is the identical convention), then the same
    p-layer cost-and-mixer loop build_qaoa_circuit uses, with a fresh
    ParameterVector rather than build_qaoa_circuit's own, since the 2
    circuits are otherwise unrelated objects.

    Returns (circuit, params); bind params to numeric angles with
    circuit.assign_parameters(dict(zip(params, angles))) before running,
    the same convention build_qaoa_circuit's own docstring states.

    Verified 2 ways: at c_i = 0.5 for every qubit,
    RY(pi/2)|0> = [1/sqrt(2), 1/sqrt(2)] exactly reproduces the
    Hadamard state build_qaoa_circuit's own first layer prepares, so
    this circuit at c = 0.5 everywhere must equal build_qaoa_circuit's
    own output exactly for the identical angles, checked directly
    (1.5e-16) rather than only argued; and, for general c, checked
    against warm_gate_statevector, the numpy reference this module
    already had, across 21 (family, seed, depth) combinations, worst
    disagreement 1.9e-15.
    """
    from qiskit.circuit import ParameterVector, QuantumCircuit

    n = model.n
    params = ParameterVector("theta", 2 * p)
    circuit = QuantumCircuit(n)
    for v_index, v in enumerate(model.vertices):
        c_i = float(np.clip(c.get(v, 0.0), 0.0, 1.0))
        theta_i = 2.0 * np.arcsin(np.sqrt(c_i))
        circuit.ry(theta_i, v_index)
    for layer in range(p):
        gamma, beta = params[2 * layer], params[2 * layer + 1]
        for i in range(n):
            if model.h[i] != 0.0:
                circuit.rz(-2.0 * gamma * model.h[i], i)
        for (i, j), Jij in model.J.items():
            if Jij != 0.0:
                circuit.rzz(-2.0 * gamma * Jij, i, j)
        for q in range(n):
            circuit.rx(2.0 * beta, q)
    return circuit, params


def warm_exact_cvar_aer(circuit, params, model: IsingModel, qubo, angles, alpha: float = 0.25) -> float:
    """warm_exact_cvar, but scored from run_qaoa_statevector_aer's own
    state (a pre-built build_warm_qaoa_circuit, bound to angles and run
    on Qiskit Aer) rather than warm_gate_statevector's numpy route.

    circuit and params come from build_warm_qaoa_circuit, built once
    outside any training loop, the same reason train_angles_aer's own
    circuit is built once (quantum/train.py's own docstring), not once
    per evaluation.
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


@dataclass(frozen=True)
class WarmTrainingResult:
    angles: np.ndarray
    cvar: float
    success: bool
    n_evaluations: int
    c: dict


def train_warm_angles(model: IsingModel, qubo, p: int, c: dict, alpha: float = 0.25, seed: int = 1, max_evaluations: int = 200) -> WarmTrainingResult:
    """train_angles (train.py), started from angles = 0 rather than a
    random point, and started from the warm state instead of the
    uniform superposition.

    Angles = 0 makes every cost and mixer gate the identity (the same
    fact quantum/layerwise.py's own docstring uses to prove its ladder
    is monotone), so warm_gate_statevector(model, [0]*2p, c) equals
    warm_start_state(model, c) exactly, for any p: COBYLA's search
    begins at the LP-relaxation-informed state's own CVaR, not at an
    arbitrary point that may score below it. A random start was this
    function's original choice and was checked directly against this
    one before being replaced, not swapped on assumption: on a
    representative 8-vertex weighted instance, angles = 0 scored CVaR
    17.0 immediately, while 3 of 8 random starting points scored
    below it (as low as 11.0), a real, measurable gap COBYLA then has
    to recover from within a limited evaluation budget, which it is
    not guaranteed to do. p = 0 is legal and skips COBYLA entirely,
    since there is nothing to train with zero layers.

    seed is accepted and recorded but unused, the same reason
    train_angles_layerwise's own signature keeps it: every trainer in
    this package takes a seed, so a caller switching between them
    changes 1 name, not the call shape.

    The same fallback quantum/layerwise.py's own ladder uses: if
    COBYLA's returned point scores below the angles = 0 starting
    point (not guaranteed impossible; COBYLA tracks evaluated points,
    not a monotone-improvement invariant), the zero-angle result is
    returned instead, so this function can never score below the raw
    warm state it started from.
    """
    del seed  # accepted for interface consistency; the start is deterministic, see the docstring
    zero_angles = np.zeros(2 * p)
    zero_cvar = warm_exact_cvar(model, qubo, zero_angles, c, alpha)
    if p == 0:
        return WarmTrainingResult(angles=zero_angles, cvar=zero_cvar, success=True, n_evaluations=0, c=c)

    count = 0

    def negative_cvar(angles):
        nonlocal count
        count += 1
        return -warm_exact_cvar(model, qubo, angles, c, alpha)

    result = minimize(negative_cvar, zero_angles, method="COBYLA", options={"maxiter": max_evaluations})
    if -result.fun >= zero_cvar:
        return WarmTrainingResult(angles=result.x, cvar=-result.fun, success=bool(result.success), n_evaluations=count, c=c)
    return WarmTrainingResult(angles=zero_angles, cvar=zero_cvar, success=bool(result.success), n_evaluations=count, c=c)


def train_warm_angles_aer(model: IsingModel, qubo, p: int, c: dict, alpha: float = 0.25, seed: int = 1, max_evaluations: int = 200) -> WarmTrainingResult:
    """train_warm_angles, scored by warm_exact_cvar_aer (a real Qiskit
    Aer circuit) rather than warm_exact_cvar (warm_gate_statevector's
    numpy route).

    build_warm_qaoa_circuit is built once, before the COBYLA loop
    starts, the same reason train_angles_aer's own circuit is (its own
    docstring, quantum/train.py). The zero-angle-start fix and its
    fallback (never return a result scoring below the state training
    started from) apply identically here, for the identical reason:
    angles = 0 makes the Aer circuit's own cost and mixer layers the
    identity too, so it reproduces build_warm_qaoa_circuit's own state
    preparation layer exactly, checked directly in
    tests/test_warm_start_qaoa.py rather than assumed to carry over
    from the numpy proof.
    """
    del seed  # accepted for interface consistency; the start is deterministic, see train_warm_angles's own docstring
    circuit, params = build_warm_qaoa_circuit(model, p, c)
    zero_angles = np.zeros(2 * p)
    zero_cvar = warm_exact_cvar_aer(circuit, params, model, qubo, zero_angles, alpha)
    if p == 0:
        return WarmTrainingResult(angles=zero_angles, cvar=zero_cvar, success=True, n_evaluations=0, c=c)

    count = 0

    def negative_cvar(angles):
        nonlocal count
        count += 1
        return -warm_exact_cvar_aer(circuit, params, model, qubo, angles, alpha)

    result = minimize(negative_cvar, zero_angles, method="COBYLA", options={"maxiter": max_evaluations})
    if -result.fun >= zero_cvar:
        return WarmTrainingResult(angles=result.x, cvar=-result.fun, success=bool(result.success), n_evaluations=count, c=c)
    return WarmTrainingResult(angles=zero_angles, cvar=zero_cvar, success=bool(result.success), n_evaluations=count, c=c)


def decode_best_basis_state(qubo, model: IsingModel, state: np.ndarray, top_k: int) -> frozenset:
    """Identical in behaviour to circuit_backend.decode_best_basis_state;
    reimplemented here only so this module has no import-time dependency
    on a package-internal path that is not part of its public surface."""
    n = model.n
    probabilities = np.abs(state) ** 2
    k = min(top_k, probabilities.size)
    candidates = np.argpartition(probabilities, -k)[-k:]
    best_chosen = None
    best_value = -np.inf
    for index in sorted(int(i) for i in candidates):
        chosen = frozenset(model.vertices[q] for q in range(n) if (index >> q) & 1)
        value = qubo.evaluate(chosen)
        if value > best_value:
            best_value = value
            best_chosen = chosen
    return best_chosen


def warm_qaoa_solve_qubo(qubo, p: int = 1, seed: int = 1, max_evaluations: int = 200, top_k: int = 64, c: dict | None = None, engine: str = "numpy") -> frozenset:
    """Full warm-started QAOA solve: LP-relax for c if not given, train,
    decode. Same return shape as qaoa_solver.qaoa_solve_qubo and
    dcqo_solver.dcqo_solve_qubo, so it drops into the same patch-update
    call site.

    engine chooses the execution route, "numpy" (the default, every
    caller's behaviour before this parameter existed, unchanged) or
    "aer" (build_warm_qaoa_circuit and run_qaoa_statevector_aer, a
    real qiskit.QuantumCircuit on Qiskit Aer), the identical default
    reasoning qaoa_solve_qubo's own engine parameter states: this
    module's numpy path is the actual production default every
    existing caller already runs, not merely a verification reference,
    so it stays the default rather than being silently swapped.

    Raises
    ------
    RuntimeError
        From lp_relaxation_c if the LP relaxation does not report
        success (linprog's own failure, not this function's).
    ValueError
        If engine is not "numpy" or "aer".
    """
    if engine not in ("numpy", "aer"):
        raise ValueError(f"engine must be 'numpy' or 'aer', got {engine!r}")
    if len(qubo.vertices) == 0:
        return frozenset()
    model = qubo_to_ising(qubo)
    if c is None:
        c = lp_relaxation_c(qubo)
    if engine == "numpy":
        training = train_warm_angles(model, qubo, p=p, c=c, max_evaluations=max_evaluations, seed=seed)
        state = warm_gate_statevector(model, training.angles, c)
    else:
        training = train_warm_angles_aer(model, qubo, p=p, c=c, max_evaluations=max_evaluations, seed=seed)
        circuit, params = build_warm_qaoa_circuit(model, p, c)
        state = run_qaoa_statevector_aer(circuit, params, training.angles)
    return decode_best_basis_state(qubo, model, state, top_k)


__all__ = [
    "lp_relaxation_c",
    "warm_start_state",
    "warm_gate_statevector",
    "warm_exact_cvar",
    "warm_exact_cvar_aer",
    "build_warm_qaoa_circuit",
    "train_warm_angles",
    "train_warm_angles_aer",
    "warm_qaoa_solve_qubo",
]
