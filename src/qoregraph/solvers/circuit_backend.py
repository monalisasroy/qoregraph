"""The shape every circuit backend in this package shares.

Four backends reach a quantum circuit: qaoa, qaoa-layerwise, dcqo, and
adapt-qaoa. They differ in how the angles are found and which gates the
layers hold, and in nothing else. The budget check, the emulation
guard, and the step that turns a statevector back into a vertex set are
identical for all 4, so they live here once. A difference between 2 of
their results is then a difference between the methods, which is what
the ablation matrix exists to report, and never a difference between
the wirings around them.

Two limits apply and they are separate facts. The qubit budget is a
device or time constraint, defaulted in qoregraph.parameters and passed
in by the caller, and exceeding it raises SolverBudgetError, which an
unattended sweep records as a skipped cell and continues past. The
emulation cap MAX_STATEVECTOR_N in quantum/qaoa.py is this machine's
memory ceiling, and exceeding it raises ValueError from the guard
inside that module. A caller always knows which wall was hit.
"""

from __future__ import annotations

import numpy as np


class SolverBudgetError(RuntimeError):
    """The input needs more qubits than the budget allows.

    Raised before any circuit work happens, with the instance size and
    the budget in the message, so an unattended sweep can record the
    cell as over budget and continue rather than dying."""


def check_qubit_budget(n: int, budget: int, backend: str) -> None:
    """Refuse an instance above the budget, naming both numbers.

    Raises
    ------
    SolverBudgetError
        If n exceeds budget.
    """
    if n > budget:
        raise SolverBudgetError(
            f"{backend} needs {n} qubits but the qubit budget is {budget}; the reduce stage "
            f"left a kernel above budget for this instance. Raise --qubit-budget, or use "
            f"a classical backend for it"
        )


def decode_best_basis_state(qubo, model, state: np.ndarray, top_k: int) -> frozenset:
    """The best-scoring vertex set among the top_k most probable states.

    Qubit q of basis index b is bit q, the convention _basis_spins in
    quantum/qaoa.py defines and every decode in this package is checked
    against rather than assuming. x_q = 1 selects model.vertices[q].

    Raises
    ------
    ValueError
        If top_k is not positive.
    """
    if top_k < 1:
        raise ValueError(f"top_k must be at least 1, got {top_k}")
    n = model.n
    probabilities = np.abs(state) ** 2
    k = min(top_k, probabilities.size)
    candidates = np.argpartition(probabilities, -k)[-k:]

    best_chosen: frozenset | None = None
    best_value = -np.inf
    for index in sorted(int(i) for i in candidates):
        chosen = frozenset(model.vertices[q] for q in range(n) if (index >> q) & 1)
        value = qubo.evaluate(chosen)
        if value > best_value:
            best_value = value
            best_chosen = chosen
    assert best_chosen is not None  # k >= 1, so the loop ran
    return best_chosen


def decode_best_from_counts(qubo, model, counts: dict, top_k: int) -> frozenset:
    """The best-scoring vertex set among the top_k most-sampled
    bitstrings, the sibling of decode_best_basis_state for a backend
    that returns measurement counts rather than a dense statevector
    (an Aer matrix-product-state run, sampled rather than materialised
    into 2^n amplitudes, since materialising 1 would defeat using MPS
    at a size that needed it).

    counts is qiskit's own get_counts() shape: {bitstring: count},
    bitstring characters ordered qubit n-1 first (Aer's own convention,
    verified directly rather than assumed: X on qubit 0 of a 4-qubit
    circuit produces "0001"), which this function reads directly.

    Raises
    ------
    ValueError
        If top_k is not positive, or counts is empty.
    """
    if top_k < 1:
        raise ValueError(f"top_k must be at least 1, got {top_k}")
    if not counts:
        raise ValueError("counts must not be empty")
    n = model.n
    ranked = sorted(counts.items(), key=lambda kv: -kv[1])[:top_k]

    best_chosen: frozenset | None = None
    best_value = -np.inf
    for bitstring, _count in ranked:
        chosen = frozenset(
            model.vertices[q] for q in range(n) if bitstring[n - 1 - q] == "1"
        )
        value = qubo.evaluate(chosen)
        if value > best_value:
            best_value = value
            best_chosen = chosen
    assert best_chosen is not None  # counts is non-empty, so the loop ran
    return best_chosen


__all__ = ["SolverBudgetError", "check_qubit_budget", "decode_best_basis_state", "decode_best_from_counts"]
