"""The qaoa-mps solver backend: a depth-p QAOA solve of a QUBO emulated
as a matrix-product state, gated by the qubit budget.

This backend runs the same circuit as the qaoa backend through a
different emulation (quantum/mps.py, TeNPy by default, Qiskit Aer's
own MPS method with engine="aer"), so it differs from the qaoa backend
only where the emulations force it to, and each difference is stated
here with its reason:

- The training objective is the expected objective value <H>, computed
  exactly from the MPS's own single-site expectations and 2-point
  correlators (TeNPy) or from Qiskit Aer's own MPS-backed Estimator
  primitive (engine="aer"), not the CVaR the qaoa backend trains. Exact
  CVaR needs the full 2^n probability vector, which is the object the
  MPS route exists to avoid storing, and a sampled CVaR would put
  sampling noise inside the optimiser; the expectation is computable
  exactly at any size the bond dimension reaches, so it is the
  objective this route can train honestly.
- The decode samples bitstrings from the MPS's own exact distribution
  and returns the best by the QUBO's own evaluate, rather than ranking
  the full probability vector's top-k, for the same reason: the full
  vector is never formed.

Both the budget contract and its error class are shared with the qaoa
backend (SolverBudgetError, solvers/qaoa_solver.py), so the matrix
command's over-budget skip handling covers both without a second code
path. The separate emulation cap MAX_STATEVECTOR_N does not apply
here; what replaces it is the bond dimension chi_max, an accuracy
budget rather than a hard wall, whose accumulated truncation weight
the TeNPy route reports (engine="aer" does not currently report a
truncation figure; Qiskit Aer's own MPS method does not expose 1 the
same way TeNPy's psi does, stated here as a real difference between
the 2 engines rather than glossed over). Given a seed the whole path
is deterministic (the seeded training start and the seeded sampling
draws are the only randomness), which the tests pin.

engine="numpy" is a misnomer kept only for interface consistency with
qaoa_solve_qubo and warm_qaoa_solve_qubo's own engine parameter; there
is no numpy MPS emulation anywhere in this package, "numpy" here means
TeNPy, this backend's own original and still-default engine, the same
"every existing caller's behaviour before this parameter existed,
unchanged" default reasoning the other 2 QAOA-family engine parameters
already state. Measured before this default was chosen, for this backend
separately from the other 2: Qiskit
Aer's own MPS-backed Estimator is markedly faster than the DCQO
backend's own shot-sampled Aer MPS route was found to be at n = 16
(tens of milliseconds against 60 to 120+ seconds, since expectation-
value computation from an MPS is a direct tensor contraction, not
repeated sampling), so the speed argument that kept dcqo_solve_qubo's
own default on Aer does not, by itself, argue for or against this
backend's own default; TeNPy stays the default because it is the
established behaviour, and switching it would be a silent change for
every existing caller, the same principle qaoa_solve_qubo's own engine
parameter already applies.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from qoregraph.parameters import (
    DEFAULT_QUBIT_BUDGET,
    MPS_CHI_MAX,
    MPS_DECODE_SAMPLES,
    MPS_TRAIN_MAX_EVALUATIONS,
    QAOA_SOLVER_DEPTH,
)
from qoregraph.quantum.mps import mps_energy, mps_energy_aer, mps_qaoa_state, mps_sample_bitstrings
from qoregraph.quantum.qaoa import build_qaoa_circuit, run_qaoa_sampled_aer
from qoregraph.quantum.ising import qubo_to_ising
from qoregraph.solvers.qaoa_solver import SolverBudgetError

MPS_ENGINES = ("numpy", "aer")


def mps_qaoa_solve_qubo(
    qubo,
    seed: int = 1,
    p: int = QAOA_SOLVER_DEPTH,
    chi_max: int = MPS_CHI_MAX,
    qubit_budget: int | None = None,
    max_evaluations: int = MPS_TRAIN_MAX_EVALUATIONS,
    n_samples: int = MPS_DECODE_SAMPLES,
    engine: str = "numpy",
) -> frozenset:
    """Solve qubo by expectation-trained depth-p QAOA emulated as an MPS
    and return the chosen vertex set.

    qubo is anything exposing the vertices/linear/quadratic/evaluate
    shape (reformulate.QUBO, maxcut.CutObjective). The return value is
    the chosen set in the QUBO's own vertex labels, a raw candidate the
    caller repairs, exactly as for every other backend.

    engine chooses the emulation, "numpy" (the default; despite the
    name, this means TeNPy, this backend's own original and only
    engine before this parameter existed, kept as the default for the
    same "do not silently change existing behaviour" reason the other
    2 QAOA-family engine parameters apply, not because it is faster:
    quantum/mps.py's own module docstring records that engine="aer" is
    markedly faster at this package's own instance sizes) or "aer"
    (Qiskit Aer's own MPS-backed Estimator for training and its own
    MPS-method sampler for decode, quantum/mps.py's own
    mps_energy_aer and quantum.qaoa.run_qaoa_sampled_aer).

    Raises
    ------
    SolverBudgetError
        If the QUBO has more variables than qubit_budget (default
        qoregraph.parameters.DEFAULT_QUBIT_BUDGET).
    ValueError
        If p, chi_max, max_evaluations, or n_samples is not positive,
        or engine is not one of MPS_ENGINES.
    ImportError
        If TeNPy is not installed (engine="numpy" only; from
        quantum/mps.py, with the install command in the message).
    """
    if p < 1:
        raise ValueError(f"p must be at least 1, got {p}")
    if max_evaluations < 1:
        raise ValueError(f"max_evaluations must be at least 1, got {max_evaluations}")
    if engine not in MPS_ENGINES:
        raise ValueError(f"engine must be one of {MPS_ENGINES}, got {engine!r}")
    budget = DEFAULT_QUBIT_BUDGET if qubit_budget is None else qubit_budget
    n = len(qubo.vertices)
    if n == 0:
        return frozenset()
    if n > budget:
        raise SolverBudgetError(
            f"qaoa-mps needs {n} qubits but the qubit budget is {budget}; the reduce stage "
            f"left a kernel above budget for this instance. Raise --qubit-budget, or use "
            f"a classical backend for it"
        )

    model = qubo_to_ising(qubo)

    if engine == "numpy":
        def negative_energy(angles: np.ndarray) -> float:
            state = mps_qaoa_state(model, angles, chi_max=chi_max)
            return -mps_energy(model, state)
    else:
        circuit, params = build_qaoa_circuit(model, p)

        def negative_energy(angles: np.ndarray) -> float:
            return -mps_energy_aer(model, circuit, params, angles, chi_max=chi_max)

    rng = np.random.default_rng(seed)
    start = rng.uniform(0.0, 2.0 * np.pi, size=2 * p)
    result = minimize(
        negative_energy,
        start,
        method="COBYLA",
        options={"maxiter": max_evaluations, "rhobeg": 0.5},
    )
    trained_angles = result.x

    if engine == "numpy":
        state = mps_qaoa_state(model, trained_angles, chi_max=chi_max)
        sampled_indices = sorted(set(mps_sample_bitstrings(state, n_samples=n_samples, seed=seed)))
    else:
        counts = run_qaoa_sampled_aer(
            circuit,
            params,
            trained_angles,
            shots=n_samples,
            aer_method="matrix_product_state",
            seed=seed,
            backend_options={"matrix_product_state_max_bond_dimension": int(chi_max)},
        )
        sampled_indices = sorted({int(bitstring, 2) for bitstring in counts})

    best_chosen: frozenset | None = None
    best_value = -np.inf
    for index in sampled_indices:
        chosen = frozenset(model.vertices[q] for q in range(n) if (index >> q) & 1)
        value = qubo.evaluate(chosen)
        if value > best_value:
            best_value = value
            best_chosen = chosen
    assert best_chosen is not None  # n_samples >= 1, so the loop ran
    return best_chosen


__all__ = ["MPS_ENGINES", "mps_qaoa_solve_qubo"]
