"""ADAPT-QAOA: choose each mixer by its energy gradient, then train it.

Fixed-shape QAOA spends every layer on the same transverse-field mixer,
whether or not that operator moves the energy on this instance.
ADAPT-QAOA (Zhu, Tang, Barron, Calderon-Vargas, Mayhall, Barnes, and
Economou, Phys. Rev. Res. 4, 033029, 2022) grows the circuit instead:
at each round it asks every candidate operator how fast the energy
would fall if that operator were added next, adds the winner, and
repeats. The shape of the circuit becomes part of the answer, and the
sequence of operators is reported beside the energy because it is a
result, not an implementation detail.

The score. For a candidate A, the derivative of the energy with respect
to the angle that would multiply it, evaluated at that angle 0, is

    dE/dtheta_A = 2 Im <psi| H_P A |psi>

which is minus the <psi| i [H_P, A] |psi> the literature quotes, that
expression being written for the opposite rotation sense. It costs
1 operator application, 1 diagonal multiply, and 1 inner product per
candidate. That closed form is a hypothesis until checked,
so tests/test_adapt.py finite-differences the energy of the actual
circuit and requires the 2 to agree; the sign convention is fixed by
that check rather than by reading it off a paper.

Where the score is taken. The standard presentation adds the cost layer
first and scores the mixer after it, which needs gamma for the round
that has not been chosen yet. The package resolves the circularity by
scoring at gamma = 0, the point the round starts from, which is the
state the new mixer will act on when training begins. The choice is
stated here because it is a choice.

The pool. Every single-qubit X_q and Y_q, and the uniform transverse
field sum_i X_i. Including the uniform operator lets the growth
recover plain QAOA when that is what the instance wants, so a
comparison against the qaoa backend measures whether adaptation helps
rather than whether a different ansatz family helps.

Training. Each round trains its own gamma and beta with every earlier
angle frozen, starting from (0, 0), the same block-by-block schedule
quantum/layerwise.py uses and for the same reason: 2 angles at a time
keeps the search away from the plateau a widening joint search runs
into, and starting at (0, 0) reproduces the previous round's state
exactly, so the energy ladder cannot fall as the circuit grows. What is
given up is that an operator chosen early keeps the angle it was given.

Stopping. The growth stops when the largest score falls below
gradient_threshold, meaning no candidate moves the energy, or when
max_rounds is reached, whichever comes first, and which of the 2 fired
is recorded.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from qoregraph.quantum.ising import IsingModel
from qoregraph.quantum.qaoa import (
    MAX_STATEVECTOR_N,
    apply_diagonal,
    apply_single_qubit_gate,
    cost_unitary_diagonal,
    initial_state,
    _guard_n,
)

PAULI_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
PAULI_Y = np.array([[0.0, -1j], [1j, 0.0]], dtype=complex)


@dataclass(frozen=True)
class PoolOperator:
    """1 candidate mixer: a name, an axis, and the qubits it acts on.

    qubits is a tuple so that a single-qubit candidate and the uniform
    transverse field are the same kind of object, differing only in how
    many positions they name.
    """

    name: str
    axis: str
    qubits: tuple

    def apply(self, state: np.ndarray, n: int) -> np.ndarray:
        """A|psi>, the operator itself rather than its exponential."""
        pauli = PAULI_X if self.axis == "x" else PAULI_Y
        out = np.zeros_like(state)
        for qubit in self.qubits:
            out = out + apply_single_qubit_gate(state, n, qubit, pauli)
        return out

    def evolve(self, state: np.ndarray, n: int, beta: float) -> np.ndarray:
        """exp(-i beta A)|psi>, which factorises because the terms of A
        act on distinct qubits and therefore commute."""
        half = beta
        cos, sin = np.cos(half), np.sin(half)
        if self.axis == "x":
            gate = np.array([[cos, -1j * sin], [-1j * sin, cos]], dtype=complex)
        else:
            gate = np.array([[cos, -sin], [sin, cos]], dtype=complex)
        for qubit in self.qubits:
            state = apply_single_qubit_gate(state, n, qubit, gate)
        return state


def build_pool(n: int) -> tuple[PoolOperator, ...]:
    """Every single-qubit X and Y, plus the uniform transverse field."""
    pool = [PoolOperator(name="X-all", axis="x", qubits=tuple(range(n)))]
    for qubit in range(n):
        pool.append(PoolOperator(name=f"X{qubit}", axis="x", qubits=(qubit,)))
        pool.append(PoolOperator(name=f"Y{qubit}", axis="y", qubits=(qubit,)))
    return tuple(pool)


def energy_diagonal(model: IsingModel) -> np.ndarray:
    """H_P as its diagonal over the computational basis, offset included."""
    from qoregraph.quantum.qaoa import _basis_spins  # local: private to that module

    spins = _basis_spins(model.n)
    diagonal = np.full(1 << model.n, model.offset)
    diagonal += spins @ model.h
    for (i, j), coefficient in model.J.items():
        diagonal += coefficient * spins[:, i] * spins[:, j]
    return diagonal


def gradient_score(state: np.ndarray, diagonal: np.ndarray, operator: PoolOperator, n: int) -> float:
    """dE/dtheta at theta = 0 for the state exp(-i theta A)|psi>, signed.

    Expanding the derivative gives 2 Im <psi| H_P A |psi>, which is
    minus the <psi| i [H_P, A] |psi> the ADAPT literature quotes,
    because that expression is written for the opposite rotation sense.
    The sign here was fixed by the finite-difference check in
    tests/test_adapt.py rather than read off the paper: the first
    version of this function carried the other sign, agreed with the
    difference to 4e-10 in magnitude, and disagreed with it in sign,
    which is exactly the failure a magnitude-only check would have
    passed. The selection uses the magnitude, so the sign changes no
    result; it is carried correctly because a signed quantity that is
    wrong is a defect waiting for the first caller who needs the sign.
    """
    applied = operator.apply(state, n)
    return float(2.0 * np.imag(np.vdot(state, diagonal * applied)))


@dataclass(frozen=True)
class AdaptResult:
    """The grown circuit and everything needed to reproduce or read it.

    sequence names the operator chosen at each round, in order, which is
    part of the answer. angles is flat, 2 entries per round. Every
    ladder is 1 entry per round: energy_by_round is the objective after
    that round's training, score_by_round the winning gradient
    magnitude that selected the operator. stopped_on is
    "gradient", "rounds", or "empty" so a reader knows which bound bit.
    """

    state: np.ndarray
    sequence: tuple
    angles: np.ndarray
    energy: float
    energy_by_round: tuple
    score_by_round: tuple
    stopped_on: str
    n_evaluations: int


def adapt_qaoa(
    model: IsingModel,
    max_rounds: int = 4,
    gradient_threshold: float = 1e-8,
    max_evaluations_per_round: int = 60,
) -> AdaptResult:
    """Grow and train an ADAPT-QAOA circuit on model, maximising <H_P>.

    The sense is the package's, not the annealing literature's. An
    IsingModel here is built so that offset + sum h z + sum J zz
    equals the QUBO's own f(x), and every QUBO in this package is
    maximised, so the target is the top of the spectrum. Getting
    this backwards still returns an answer, because the decode
    picks the best of the most probable basis states and rescues
    part of it, which is why the first version of this function
    scored 0.333 of the optimum on an 8-vertex instance instead of
    failing outright, and why the stress campaign caught it and the
    unit tests did not.

    The objective is the Ising energy itself rather than the CVaR the
    other trainers score, because the gradient identity that selects
    each operator is an identity about the energy; scoring the
    selection with 1 objective and the training with another would make
    the 2 halves of a round disagree about what improvement means.

    Raises
    ------
    ValueError
        If max_rounds is less than 1, or from the statevector guard if
        model.n exceeds the emulation cap in quantum/qaoa.py.
    """
    if max_rounds < 1:
        raise ValueError(f"max_rounds must be at least 1, got {max_rounds}")

    n = model.n
    if n == 0:
        return AdaptResult(
            state=np.ones(1, dtype=complex),
            sequence=(),
            angles=np.zeros(0),
            energy=float(model.offset),
            energy_by_round=(),
            score_by_round=(),
            stopped_on="empty",
            n_evaluations=0,
        )
    _guard_n(n)

    diagonal = energy_diagonal(model)
    pool = build_pool(n)
    state = initial_state(n)

    sequence: list = []
    angles: list = []
    energies: list = []
    scores: list = []
    evaluations = 0
    stopped_on = "rounds"

    def energy_of(vector: np.ndarray) -> float:
        return float(np.sum(np.abs(vector) ** 2 * diagonal))

    for _round in range(max_rounds):
        magnitudes = [abs(gradient_score(state, diagonal, a, n)) for a in pool]
        best_index = int(np.argmax(magnitudes))  # ties break to the lowest pool index, recorded
        best_score = magnitudes[best_index]
        if best_score < gradient_threshold:
            stopped_on = "gradient"
            break
        operator = pool[best_index]

        count = 0

        def objective(pair, operator=operator, state=state):
            nonlocal count
            count += 1
            trial = apply_diagonal(state, cost_unitary_diagonal(model, float(pair[0])))
            trial = operator.evolve(trial, n, float(pair[1]))
            return -energy_of(trial)  # COBYLA minimises; the package maximises

        result = minimize(
            objective, np.zeros(2), method="COBYLA", options={"maxiter": max_evaluations_per_round}
        )
        evaluations += count

        # (0, 0) reproduces the state this round started from, so a
        # round that scored worse than its own starting point is
        # replaced by it and the ladder stays monotone.
        starting_energy = energy_of(state)
        gamma, beta = (float(result.x[0]), float(result.x[1]))
        if -result.fun < starting_energy:
            gamma, beta = 0.0, 0.0

        state = apply_diagonal(state, cost_unitary_diagonal(model, gamma))
        state = operator.evolve(state, n, beta)

        sequence.append(operator.name)
        angles.extend([gamma, beta])
        energies.append(energy_of(state))
        scores.append(float(best_score))

    return AdaptResult(
        state=state,
        sequence=tuple(sequence),
        angles=np.array(angles),
        energy=energy_of(state),
        energy_by_round=tuple(energies),
        score_by_round=tuple(scores),
        stopped_on=stopped_on,
        n_evaluations=evaluations,
    )


# --- Qiskit Aer route for the training step only. Gradient selection
# stays on numpy in both engines, a stated design choice, not a gap:
# each round scores every pool candidate (2n + 1 of them) with 1 cheap
# O(2^n) inner product each, already materialising the current state
# (this backend, unlike qaoa-mps, has no reason to avoid the dense
# state, so there is no MPS-style motivation to move this step off
# it), and doing that same small computation through 2n + 1 separate
# Aer calls per round would trade a fast batch of numpy work for that
# many primitive-call overheads, almost certainly slower, not checked
# further because the training step below is where an Aer circuit's
# own reuse (bind new angles into an already-built circuit) pays
# for itself, the identical reason every other Aer route in this
# package was built where COBYLA repeats an evaluation many times.


def build_adapt_qaoa_circuit(model: IsingModel, sequence: tuple):
    """A parametrised qiskit.circuit.QuantumCircuit for a given,
    already-chosen sequence of pool operators (1 per round, in the
    order adapt_qaoa's own gradient selection picked them): a
    Hadamard layer, then, per round, the cost layer (RZ/RZZ, the same
    sign convention build_qaoa_circuit uses) and that round's own
    mixer, RX for an x-axis operator or RY for a y-axis one, applied
    to exactly the qubits that PoolOperator names (every qubit for
    "X-all", 1 qubit for every other pool member).

    2 free parameters per round (gamma, beta), a fresh ParameterVector,
    matching build_qaoa_circuit's and build_warm_qaoa_circuit's own
    convention: bind with circuit.assign_parameters(dict(zip(params,
    angles))) before running.

    Checked directly against adapt_qaoa's own numpy energy_of, not
    only argued from the gate algebra: given the identical sequence
    and angles a completed numpy run produced, this circuit's own
    energy (run_qaoa_statevector_aer's state, scored against
    energy_diagonal) matched to machine precision (worst 6.2e-15)
    across 8 instances, both problem families, exercising all 3 pool
    member shapes ("X-all", a single-qubit X, a single-qubit Y), not
    only 1 of them.
    """
    from qiskit.circuit import ParameterVector, QuantumCircuit

    n = model.n
    p = len(sequence)
    params = ParameterVector("theta", 2 * p)
    circuit = QuantumCircuit(n)
    circuit.h(range(n))
    for layer, operator in enumerate(sequence):
        gamma, beta = params[2 * layer], params[2 * layer + 1]
        for i in range(n):
            if model.h[i] != 0.0:
                circuit.rz(-2.0 * gamma * model.h[i], i)
        for (i, j), Jij in model.J.items():
            if Jij != 0.0:
                circuit.rzz(-2.0 * gamma * Jij, i, j)
        if operator.axis == "x":
            for q in operator.qubits:
                circuit.rx(2.0 * beta, q)
        else:
            for q in operator.qubits:
                circuit.ry(2.0 * beta, q)
    return circuit, params


def adapt_qaoa_aer(
    model: IsingModel,
    max_rounds: int = 4,
    gradient_threshold: float = 1e-8,
    max_evaluations_per_round: int = 60,
) -> AdaptResult:
    """adapt_qaoa, with each round's own 2-angle training scored by a
    real Qiskit Aer circuit (build_adapt_qaoa_circuit,
    run_qaoa_statevector_aer) rather than the numpy apply_diagonal and
    PoolOperator.evolve chain adapt_qaoa uses; gradient selection
    itself is unchanged (see this module's own note above for why).

    A fresh circuit is built once per round, not once per evaluation
    and not once for the whole call, since the sequence itself grows
    by 1 operator each round; the same grain-size choice
    train_angles_layerwise_aer already makes for the same structural
    reason (quantum/layerwise.py's own docstring).

    The angles = 0 monotonicity fallback (a round that scored worse
    than its own starting point is replaced by it) applies here for
    the identical algebraic reason it does everywhere else in this
    package: the cost and mixer gates are both the identity at
    gamma = beta = 0, so the circuit exactly reproduces the state the
    round started from. Checked directly across 20 instances, holds
    with 0 violations.

    A more severe form of the numpy/Aer divergence measured elsewhere
    in this package, stated plainly rather than glossed over: because
    the gradient selection each round reads the state the previous
    round's own training produced, a difference in that state (from
    the roughly 1e-15 gap between the numpy and Aer routes, the same
    gap train_angles_aer's own docstring already names) can flip which
    pool candidate has the largest gradient magnitude, changing the
    discrete sequence of chosen operators, not only the continuous
    angles along an otherwise-shared trajectory. Checked directly
    across 8 instances: only 4 of 8 reached the identical sequence as
    the numpy route; among those 4, the final energy still differed at
    the level train_angles_aer's own docstring already reports for the
    joint trainer. This is a property of chaining a discrete choice
    onto a continuous, floating-point-sensitive optimiser, not a
    defect in the circuit construction itself, which is verified
    separately (this function's own docstring above, machine
    precision) to reproduce a given, already-fixed sequence exactly.
    """
    if max_rounds < 1:
        raise ValueError(f"max_rounds must be at least 1, got {max_rounds}")

    n = model.n
    if n == 0:
        return AdaptResult(
            state=np.ones(1, dtype=complex),
            sequence=(),
            angles=np.zeros(0),
            energy=float(model.offset),
            energy_by_round=(),
            score_by_round=(),
            stopped_on="empty",
            n_evaluations=0,
        )
    _guard_n(n)

    from qoregraph.quantum.qaoa import run_qaoa_statevector_aer

    diagonal = energy_diagonal(model)
    pool = build_pool(n)
    state = initial_state(n)

    sequence_ops: list = []
    angles: list = []
    energies: list = []
    scores: list = []
    evaluations = 0
    stopped_on = "rounds"

    def energy_of(vector: np.ndarray) -> float:
        return float(np.sum(np.abs(vector) ** 2 * diagonal))

    for _round in range(max_rounds):
        magnitudes = [abs(gradient_score(state, diagonal, a, n)) for a in pool]
        best_index = int(np.argmax(magnitudes))
        best_score = magnitudes[best_index]
        if best_score < gradient_threshold:
            stopped_on = "gradient"
            break
        operator = pool[best_index]
        sequence_ops.append(operator)

        circuit, params = build_adapt_qaoa_circuit(model, tuple(sequence_ops))
        prefix = list(angles)
        count = 0

        def objective(pair, prefix=prefix, circuit=circuit, params=params):
            nonlocal count
            count += 1
            trial_state = run_qaoa_statevector_aer(circuit, params, np.array(prefix + list(pair)))
            return -energy_of(trial_state)

        result = minimize(
            objective, np.zeros(2), method="COBYLA", options={"maxiter": max_evaluations_per_round}
        )
        evaluations += count

        starting_energy = energy_of(state)
        gamma, beta = (float(result.x[0]), float(result.x[1]))
        if -result.fun < starting_energy:
            gamma, beta = 0.0, 0.0

        final_state = run_qaoa_statevector_aer(circuit, params, np.array(prefix + [gamma, beta]))

        angles.extend([gamma, beta])
        state = final_state
        energies.append(energy_of(state))
        scores.append(float(best_score))

    return AdaptResult(
        state=state,
        sequence=tuple(op.name for op in sequence_ops),
        angles=np.array(angles),
        energy=energy_of(state),
        energy_by_round=tuple(energies),
        score_by_round=tuple(scores),
        stopped_on=stopped_on,
        n_evaluations=evaluations,
    )


__all__ = [
    "AdaptResult",
    "PoolOperator",
    "adapt_qaoa",
    "adapt_qaoa_aer",
    "build_adapt_qaoa_circuit",
    "build_pool",
    "energy_diagonal",
    "gradient_score",
]
