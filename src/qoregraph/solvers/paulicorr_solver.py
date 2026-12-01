"""The paulicorr solver backend: a QUBO solved by Pauli correlation
encoding on about m^(1/k) qubits, gated by the qubit budget.

Every other circuit backend here spends 1 qubit per variable, so the
qubit budget decides which instances it can attempt at all and the
reduce stage's job is to bring the kernel under it. This backend
spends 1 Pauli correlation per variable (quantum/paulicorr.py), so on
the default budget of 16 qubits it holds 360 variables at order 2 and
1680 at order 3: every committed instance in this package, the
320-site wind-farm ladders included, fits without reduction. The
budget still applies, as a device constraint checked before any
circuit work with the numbers in the message (check_qubit_budget,
the same contract as qaoa), and the compression order defaults to the
lowest one the budget allows.

The solve: choose the order and the qubit count, assign the strings,
and for every alpha in the sweep and every random start train the
brickwork circuit by Adam on the relaxed QUBO objective; read each
variable as the sign of its correlation; run the paper's single-flip
pass on the QUBO's own evaluate, which is part of the method as the
paper defines it and is problem-agnostic here because it climbs f
rather than any one objective; keep the best candidate over all
starts and alphas by qubo.evaluate. The returned set is a raw
candidate in the same sense as every other backend's: the caller
repairs it (repair_to_independent_set, repair_to_budget) and checks
it with the independent checker. Given a seed the path is
deterministic up to floating-point summation order inside XLA, which
the tests pin at the level of the returned set.

jax is a direct dependency of the package since this backend landed;
SolverUnavailableError remains for an environment where the import
fails, with the install command in the message.
"""

from __future__ import annotations

import numpy as np

from qoregraph.parameters import (
    DEFAULT_QUBIT_BUDGET,
    PAULICORR_EPOCHS,
    PAULICORR_LAYERS,
    PAULICORR_LEARNING_RATE,
    PAULICORR_ORDER,
    PAULICORR_STARTS,
)
from qoregraph.quantum import paulicorr
from qoregraph.quantum.ising import qubo_to_ising
from qoregraph.solvers.circuit_backend import SolverBudgetError, check_qubit_budget


class SolverUnavailableError(RuntimeError):
    """jax, the optional dependency this backend needs, is not installed."""


def single_flip_pass(qubo, model, chosen: set) -> set:
    """One pass of single-variable flips in qubit order, keeping a flip
    when qubo.evaluate rises: the paper's post-processing, on the QUBO's
    own objective."""
    chosen = set(chosen)
    value = qubo.evaluate(chosen)
    for v in model.vertices:
        if v in chosen:
            chosen.discard(v)
        else:
            chosen.add(v)
        trial = qubo.evaluate(chosen)
        if trial > value:
            value = trial
        elif v in chosen:
            chosen.discard(v)
        else:
            chosen.add(v)
    return chosen


def paulicorr_solve_qubo(
    qubo,
    seed: int = 1,
    qubit_budget: int | None = None,
    order: int | None = PAULICORR_ORDER,
    layers: int | None = PAULICORR_LAYERS,
    starts: int = PAULICORR_STARTS,
    epochs: int = PAULICORR_EPOCHS,
    learning_rate: float = PAULICORR_LEARNING_RATE,
    alpha: float | None = None,
) -> frozenset:
    """Solve qubo by Pauli correlation encoding and return the chosen vertex set.

    qubo is anything exposing the vertices/linear/quadratic/evaluate
    shape (reformulate.QUBO, maxcut.CutObjective,
    coverage.CoverageObjective). order None picks the lowest
    compression order that fits the budget; layers None applies the
    depth rule; alpha None sweeps quantum/paulicorr.alpha_candidates.

    Raises
    ------
    SolverBudgetError
        If no order up to 6 holds the variables within qubit_budget
        (default qoregraph.parameters.DEFAULT_QUBIT_BUDGET), or the
        requested order needs more qubits than the budget.
    SolverUnavailableError
        If jax is not installed.
    ValueError
        If starts, epochs, or a given order or layer count is not
        positive, or layers is odd.
    """
    if starts < 1 or epochs < 1:
        raise ValueError(f"starts and epochs must be at least 1, got {starts} and {epochs}")
    budget = DEFAULT_QUBIT_BUDGET if qubit_budget is None else qubit_budget
    m = len(qubo.vertices)
    if m == 0:
        return frozenset()
    if order is None:
        try:
            order = paulicorr.lowest_order_within(m, budget)
        except ValueError as exc:
            raise SolverBudgetError(
                f"paulicorr cannot hold {m} variables within the qubit budget {budget} at any order up to 6; "
                f"raise --qubit-budget, or use a classical backend for it ({exc})"
            ) from exc
    if order < 1:
        raise ValueError(f"order must be at least 1, got {order}")
    n = paulicorr.qubits_needed(m, order)
    check_qubit_budget(n, budget, "paulicorr")
    if m == 1:
        # 1 variable: the sign read-out is a single bit, decided by evaluate directly.
        (v,) = tuple(qubo.vertices)
        return frozenset([v]) if qubo.evaluate({v}) >= qubo.evaluate(set()) else frozenset()
    layers = paulicorr.default_layers(m, n) if layers is None else layers
    if layers < 1 or layers % 2:
        raise ValueError(f"layers must be a positive even number, got {layers}")

    model = qubo_to_ising(qubo)
    strings = paulicorr.assign(m, n, order)
    nu = paulicorr.objective_scale(qubo, model, np.random.default_rng(seed))
    alphas = [alpha] if alpha is not None else paulicorr.alpha_candidates(n, order)

    try:
        run = paulicorr.make_trainer(qubo, model, strings, n, layers, nu)
    except ImportError as exc:
        raise SolverUnavailableError(
            'paulicorr needs jax, a direct dependency of this package: pip install -e "." '
            '(or plain "pip install jax") and try again'
        ) from exc
    best_chosen: set | None = None
    best_value = -np.inf
    for a in alphas:
        for s in range(starts):
            ev, _epochs, _loss = run(a, seed + s, epochs, learning_rate)
            raw = {model.vertices[q] for q in range(m) if ev[q] >= 0}
            chosen = single_flip_pass(qubo, model, raw)
            value = qubo.evaluate(chosen)
            if value > best_value:
                best_value, best_chosen = value, chosen
    assert best_chosen is not None  # starts >= 1, so the loop ran
    return frozenset(best_chosen)


__all__ = ["SolverBudgetError", "SolverUnavailableError", "paulicorr_solve_qubo", "single_flip_pass"]
