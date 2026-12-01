"""The adapt-qaoa solver backend: a circuit grown by gradient selection.

The circuit shape is part of what this backend computes, so the
operator sequence it chose is available on the result of
quantum/adapt.adapt_qaoa and is reported wherever the sequence is what
a reader needs. This wrapper returns the vertex set, the same shape
every other backend returns, so the dispatcher treats all of them
alike.

The growth is deterministic: the pool is enumerated in a fixed order,
ties in the gradient score break to the lowest pool index, and each
round trains from angles 0, so the backend takes no seed. That is
stated because the other variational backends here do take one, and a
reader comparing them should know which results move between runs.

engine chooses the training execution route, "numpy" (the default,
every existing caller's behaviour before this parameter existed,
unchanged) or "aer" (quantum.adapt.adapt_qaoa_aer, a real
qiskit.QuantumCircuit built fresh each round). Gradient selection
itself is unchanged by engine, in both cases numpy, a stated design
choice recorded in quantum/adapt.py's own module comment: it is a
cheap, small computation over the operator pool that a batch of Aer
primitive calls would very likely make slower, not faster, unlike the
per-round training step, where an Aer circuit's own reuse (bind new
angles rather than rebuild) is the same reason every other Aer route
in this package exists. engine="aer" carries a real, larger
consequence than the other QAOA-family engine parameters do, stated
there rather than repeated here in full: because each round's own
gradient selection reads the state the previous round's training
produced, the roughly 1e-15 numpy/Aer gap can flip which operator gets
chosen next, not only shift the angles along a shared path, so
engine="aer" is not expected to reproduce engine="numpy"'s own
sequence, only to be a legitimate execution of the identical
algorithm.
"""

from __future__ import annotations

from qoregraph.parameters import (
    ADAPT_GRADIENT_THRESHOLD,
    ADAPT_MAX_EVALUATIONS_PER_ROUND,
    ADAPT_MAX_ROUNDS,
    DEFAULT_QUBIT_BUDGET,
    QAOA_DECODE_TOP_K,
)
from qoregraph.quantum.adapt import adapt_qaoa, adapt_qaoa_aer
from qoregraph.quantum.ising import qubo_to_ising
from qoregraph.solvers.circuit_backend import check_qubit_budget, decode_best_basis_state

ADAPT_ENGINES = ("numpy", "aer")


def adapt_solve_qubo(
    qubo,
    max_rounds: int = ADAPT_MAX_ROUNDS,
    gradient_threshold: float = ADAPT_GRADIENT_THRESHOLD,
    max_evaluations_per_round: int = ADAPT_MAX_EVALUATIONS_PER_ROUND,
    qubit_budget: int | None = None,
    top_k: int = QAOA_DECODE_TOP_K,
    engine: str = "numpy",
) -> frozenset:
    """Solve qubo by ADAPT-QAOA and return the chosen vertex set.

    Raises
    ------
    SolverBudgetError
        If the QUBO has more variables than qubit_budget.
    ValueError
        From the statevector guard above the emulation cap, from
        adapt_qaoa/adapt_qaoa_aer for a round limit below 1, and if
        engine is not one of ADAPT_ENGINES.
    """
    if engine not in ADAPT_ENGINES:
        raise ValueError(f"engine must be one of {ADAPT_ENGINES}, got {engine!r}")
    budget = DEFAULT_QUBIT_BUDGET if qubit_budget is None else qubit_budget
    n = len(qubo.vertices)
    if n == 0:
        return frozenset()
    check_qubit_budget(n, budget, "adapt-qaoa")

    model = qubo_to_ising(qubo)
    grow = adapt_qaoa if engine == "numpy" else adapt_qaoa_aer
    result = grow(
        model,
        max_rounds=max_rounds,
        gradient_threshold=gradient_threshold,
        max_evaluations_per_round=max_evaluations_per_round,
    )
    return decode_best_basis_state(qubo, model, result.state, top_k)


__all__ = ["ADAPT_ENGINES", "adapt_solve_qubo"]
