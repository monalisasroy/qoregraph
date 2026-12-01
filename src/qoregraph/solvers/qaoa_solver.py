"""The qaoa solver backend: a depth-p QAOA statevector solve of a QUBO,
gated by the qubit budget.

This is the backend that makes the qubit budget a real contract rather
than a reporting convention. Every other backend in this package is
classical and runs at any instance size; this one consumes qubits, 1
per QUBO variable, and refuses an input above the budget with the
numbers in the message, so the pre-processing stage's job (bring the
kernel at or below the budget) is checked exactly where a quantum stage
would start. The budget (device or time constraint, default in
qoregraph.parameters) and the emulation cap (MAX_STATEVECTOR_N, the
memory ceiling in quantum/qaoa.py) are different limits and raise
different errors, so a caller always knows which wall was hit.

The solve itself reuses the package's own verified machinery end to
end: qubo_to_ising for the exact QUBO-to-Ising substitution,
train_angles for CVaR-scored COBYLA angle training, and
gate_statevector for the circuit emulation. The returned candidate is
the best-scoring bitstring, by the QUBO's own evaluate, among the
top_k most probable basis states of the trained statevector; it is a
raw candidate in the same sense as every other backend's output, and
the caller repairs it. Given a seed the whole path is deterministic
(the only randomness is the seeded training start), which the tests
pin.

engine chooses which execution route computes that same physics:
"numpy" (the default, and every caller's behaviour before this
parameter existed, unchanged) runs train_angles and gate_statevector,
this package's own from-scratch simulator; "aer" runs train_angles_aer
and run_qaoa_statevector_aer, a real qiskit.QuantumCircuit on Qiskit
Aer. Unlike dcqo_solve_qubo's own backend= parameter, this one
defaults to the numpy route rather than Aer, a deliberate difference,
not an oversight: DCQO's numpy path was always a verification
reference, never itself the production default a caller's code
depended on, so switching its default to Aer changed nothing a caller
could observe; QAOA's numpy path is the opposite, the actual default
every existing caller already runs, and quantum/train.py's own
docstring for train_angles_aer records a real, measured reason not to
swap it silently: the numpy and Aer routes agree on amplitudes only to
about 1e-15, not exactly, and COBYLA's own simplex search is sensitive
enough to that scale that its evaluation count, and in principle its
final angles, can differ between them. "aer" is offered as an explicit
choice for a caller who wants Aer's own execution engine (a step
toward Qiskit Aer parity across every quantum-circuit backend in this
package, point 1 of the session's own original scope), not as a
silent replacement for what every caller already gets.

Only the joint trainer has an Aer route so far. training="layerwise"
still runs quantum/layerwise.py's own numpy trainer regardless of
engine, stated here as an open gap rather than silently ignored;
engine="aer" with training="layerwise" raises rather than falling back
to numpy without saying so.

num_starts (default 1, every existing caller's behaviour unchanged)
runs num_starts independent random-restart COBYLA trials via
quantum/train.py's own train_angles_multistart, keeping the best-CVaR
result (independent random restarts, a textbook technique), for the
identical joint-numpy path only; combined
with training="layerwise" or engine="aer" it raises rather than
silently apply to only part of what a caller asked for or silently
ignore the rest.
"""

from __future__ import annotations

from qoregraph.parameters import (
    DEFAULT_QUBIT_BUDGET,
    QAOA_DECODE_TOP_K,
    QAOA_LAYERWISE_EVALUATIONS_PER_LAYER,
    QAOA_SOLVER_DEPTH,
    QAOA_TRAIN_MAX_EVALUATIONS,
)
from qoregraph.quantum.layerwise import train_angles_layerwise, train_angles_layerwise_aer
from qoregraph.quantum.ising import qubo_to_ising
from qoregraph.quantum.qaoa import build_qaoa_circuit, gate_statevector, run_qaoa_statevector_aer
from qoregraph.quantum.train import train_angles, train_angles_aer, train_angles_multistart
from qoregraph.solvers.circuit_backend import (
    SolverBudgetError,
    check_qubit_budget,
    decode_best_basis_state,
)

QAOA_ENGINES = ("numpy", "aer")


def qaoa_solve_qubo(
    qubo,
    seed: int = 1,
    p: int = QAOA_SOLVER_DEPTH,
    qubit_budget: int | None = None,
    max_evaluations: int = QAOA_TRAIN_MAX_EVALUATIONS,
    top_k: int = QAOA_DECODE_TOP_K,
    training: str = "joint",
    engine: str = "numpy",
    num_starts: int = 1,
) -> frozenset:
    """Solve qubo by trained depth-p QAOA and return the chosen vertex set.

    qubo is anything exposing the vertices/linear/quadratic/evaluate
    shape (reformulate.QUBO, maxcut.CutObjective). The return value is
    the chosen set in the QUBO's own vertex labels: for the penalty
    route the caller decodes it with decode_independent_set (the
    identity there), and for Max-Cut it is directly one side of the
    cut.

    Raises
    ------
    SolverBudgetError
        If the QUBO has more variables than qubit_budget (default
        qoregraph.parameters.DEFAULT_QUBIT_BUDGET).
    ValueError
        From the statevector guard, if the input exceeds the separate
        emulation cap MAX_STATEVECTOR_N; if p or top_k is not positive;
        if training is not "joint" or "layerwise"; if engine is not
        one of QAOA_ENGINES; if num_starts is less than 1; and if
        num_starts > 1 is combined with training="layerwise" or
        engine="aer", neither of which train_angles_multistart covers.
    """
    if p < 1:
        raise ValueError(f"p must be at least 1, got {p}")
    if training not in ("joint", "layerwise"):
        raise ValueError(f"training must be 'joint' or 'layerwise', got {training!r}")
    if engine not in QAOA_ENGINES:
        raise ValueError(f"engine must be one of {QAOA_ENGINES}, got {engine!r}")
    if num_starts < 1:
        raise ValueError(f"num_starts must be at least 1, got {num_starts}")
    if num_starts > 1 and (training != "joint" or engine != "numpy"):
        raise ValueError(
            f"num_starts > 1 is only implemented for training='joint', engine='numpy' "
            f"(got training={training!r}, engine={engine!r}); train_angles_multistart has no "
            f"layerwise or Aer route yet"
        )
    budget = DEFAULT_QUBIT_BUDGET if qubit_budget is None else qubit_budget
    n = len(qubo.vertices)
    if n == 0:
        return frozenset()
    check_qubit_budget(n, budget, "qaoa" if training == "joint" else "qaoa-layerwise")

    model = qubo_to_ising(qubo)
    if training == "joint":
        if engine == "numpy":
            if num_starts > 1:
                trained = train_angles_multistart(
                    model, qubo, p=p, seed=seed, max_evaluations=max_evaluations, num_starts=num_starts
                )
            else:
                trained = train_angles(model, qubo, p=p, seed=seed, max_evaluations=max_evaluations)
        else:
            trained = train_angles_aer(model, qubo, p=p, seed=seed, max_evaluations=max_evaluations)
        angles = trained.angles
    else:
        if engine == "numpy":
            angles = train_angles_layerwise(
                model,
                qubo,
                p=p,
                seed=seed,
                max_evaluations_per_layer=QAOA_LAYERWISE_EVALUATIONS_PER_LAYER,
            ).angles
        else:
            angles = train_angles_layerwise_aer(
                model,
                qubo,
                p=p,
                seed=seed,
                max_evaluations_per_layer=QAOA_LAYERWISE_EVALUATIONS_PER_LAYER,
            ).angles

    if engine == "numpy":
        state = gate_statevector(model, angles)
    else:
        circuit, params = build_qaoa_circuit(model, p)
        state = run_qaoa_statevector_aer(circuit, params, angles)
    return decode_best_basis_state(qubo, model, state, top_k)


__all__ = ["QAOA_ENGINES", "SolverBudgetError", "qaoa_solve_qubo"]
