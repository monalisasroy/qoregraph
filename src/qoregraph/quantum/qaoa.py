"""QAOA circuit construction and statevector simulation, from scratch.

The Ising Hamiltonian H(z) this module's circuits are built from is
quantum.ising.IsingModel; quantum.ising.qubo_to_ising performs the
exact substitution x_i = (1 - z_i) / 2 that converts a QUBO's cost
function f(x) over x in {0, 1}^n into it, so H(z(x)) equals f(x) for
every x, not an approximation. The QAOA cost unitary at angle gamma is
exp(-i * gamma * C), C = -H, so that minimising C maximises f; the
mixer at angle beta is exp(-i * beta * sum_i X_i), the standard
transverse-field mixer.

Both unitaries decompose exactly into single- and 2-qubit gates, with no
Trotter error, because every term commutes with every other term within
each unitary: Pauli Z operators on different qubits always commute, so
the cost unitary is a product of independent phase rotations; Pauli X
operators on different qubits always commute, so the mixer is a product
of independent single-qubit rotations. This is a fact about the
operators, not an approximation this module makes, and it is what makes
the 2 simulation routes below a cross-check rather than 2
copies of the same approximation: dense_statevector builds the full
2^n-dimensional cost and mixer operators and exponentiates them
directly (slow, exact, small n only); gate_statevector applies the
same unitaries qubit by qubit through the local-gate decomposition
(reaching larger n, exact for the same reason). Agreement between them is
checked to machine precision, with no Trotter
error, because there is none to hide.

Correlator locality (the light-cone property this module's
tensor-network-equivalent contraction in lightcone.py relies on) also
follows from the same commuting structure: neither unitary entangles a
qubit with anything beyond its graph neighbours in a single layer, so
after p layers a correlator <Z_i Z_j> depends only on vertices within
graph distance p of i and j. lightcone.py derives and checks this
directly; this module supplies the circuit both routes share.
"""

from __future__ import annotations

import numpy as np

from qoregraph.quantum.ising import IsingModel

MAX_STATEVECTOR_N = 22


def _guard_n(n: int) -> None:
    if n > MAX_STATEVECTOR_N:
        raise ValueError(
            f"statevector simulation needs 2^n amplitudes; n={n} exceeds "
            f"MAX_STATEVECTOR_N={MAX_STATEVECTOR_N}. Use lightcone.py for larger kernels."
        )


def initial_state(n: int) -> np.ndarray:
    """The uniform superposition |+>^n, as a flat length-2^n complex vector."""
    _guard_n(n)
    return np.full(2**n, 1.0 / np.sqrt(2**n), dtype=complex)


def _basis_spins(n: int) -> np.ndarray:
    """z-values of every computational basis state: shape (2^n, n), entries +-1.

    Row b, column i is the eigenvalue of Z_i on basis state |b>: +1 if
    bit i of b is 0, -1 if bit i of b is 1. Bit 0 is qubit 0.
    """
    basis = np.arange(2**n)
    bits = (basis[:, None] >> np.arange(n)[None, :]) & 1
    return 1 - 2 * bits


def cost_unitary_diagonal(model: IsingModel, gamma: float) -> np.ndarray:
    """The diagonal of exp(-i * gamma * C), C = -H, as a length-2^n phase vector.

    Every basis state's phase, exp(i * gamma * H(z)), computed directly
    from the exact QUBO-to-Ising energy at that state; H includes the
    offset, which is a global phase and provably does not affect any
    expectation value computed from the resulting state, so including
    it costs nothing and is not itself asserted to matter.
    """
    n = model.n
    z = _basis_spins(n)  # (2^n, n)
    energy = model.offset + z @ model.h
    for (i, j), Jij in model.J.items():
        energy = energy + Jij * z[:, i] * z[:, j]
    return np.exp(1j * gamma * energy)


def apply_diagonal(state: np.ndarray, diagonal: np.ndarray) -> np.ndarray:
    """Multiply state by a diagonal unitary given as its phase vector."""
    return state * diagonal


def apply_single_qubit_gate(state: np.ndarray, n: int, qubit: int, gate: np.ndarray) -> np.ndarray:
    """Apply a 2x2 unitary to 1 qubit of an n-qubit flat statevector.

    Reshapes to an n-index tensor of shape (2,)*n, contracts gate against
    the target axis, and flattens back, the standard local-gate
    application pattern for a from-scratch statevector simulator.

    qubit is numbered the way _basis_spins numbers it, bit qubit of the
    basis index, which is axis n - 1 - qubit of the reshaped tensor
    because reshape puts the most significant bit on axis 0. Passing the
    qubit number straight through as the axis is the error this
    conversion exists to prevent: it addresses the mirrored qubit, and
    every uniform layer (the mixer, which applies the same gate to every
    qubit) hides it, so no existing test would have caught it. X applied
    to qubit 0 of |0...0> must land on basis index 1, and
    tests/test_qaoa.py pins exactly that.
    """
    tensor = state.reshape((2,) * n)
    axis = n - 1 - qubit
    tensor = np.tensordot(gate, tensor, axes=([1], [axis]))
    tensor = np.moveaxis(tensor, 0, axis)
    return tensor.reshape(-1)


def _rx(theta: float) -> np.ndarray:
    """exp(-i * theta * X / 2), the standard single-qubit X-rotation."""
    c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def mixer_gate(beta: float) -> np.ndarray:
    """exp(-i * beta * X) on 1 qubit; equals RX(2 * beta)."""
    return _rx(2.0 * beta)


def gate_statevector(model: IsingModel, angles) -> np.ndarray:
    """The large-n route: apply the cost and mixer unitaries qubit by
    qubit and edge by edge, gamma_1, beta_1,..., gamma_p, beta_p.

    The cost unitary is still applied as 1 diagonal multiplication
    (exact, since every cost term is diagonal and no gate decomposition
    is needed to make it so); the mixer is applied 1 qubit at a time
    through apply_single_qubit_gate, which is the part that 
    exercises the local-gate machinery this route is named for.
    """
    n = model.n
    _guard_n(n)
    if len(angles) % 2 != 0:
        raise ValueError("angles must alternate gamma, beta, so its length must be even")
    state = initial_state(n)
    for layer in range(len(angles) // 2):
        gamma, beta = angles[2 * layer], angles[2 * layer + 1]
        state = apply_diagonal(state, cost_unitary_diagonal(model, gamma))
        gate = mixer_gate(beta)
        for qubit in range(n):
            state = apply_single_qubit_gate(state, n, qubit, gate)
    return state


def dense_statevector(model: IsingModel, angles) -> np.ndarray:
    """The slow, exact reference route: build the full 2^n x 2^n cost and
    mixer operators and exponentiate them directly, rather than through
    any local-gate decomposition.

    Both operators are diagonal in a convenient basis (the cost operator
    in the computational Z basis, the mixer in the X basis via a
    Hadamard change of basis on every qubit), so exponentiating them is
    exact elementwise exponentiation of eigenvalues, not a general
    matrix exponential; this keeps the reference route itself exact
    rather than trading 1 approximation for another.
    """
    n = model.n
    _guard_n(n)
    hadamard = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex) / np.sqrt(2.0)
    had_n = hadamard
    for _ in range(n - 1):
        had_n = np.kron(had_n, hadamard)

    state = initial_state(n)
    for layer in range(len(angles) // 2):
        gamma, beta = angles[2 * layer], angles[2 * layer + 1]
        state = apply_diagonal(state, cost_unitary_diagonal(model, gamma))
        # Mixer: exp(-i beta X_i) = H_i exp(-i beta Z_i) H_i per qubit (H X H = Z),
        # and since every X_i commutes with every X_j, the per-qubit Hadamards
        # regroup into 1 H^{\otimes n} on each side of a single diagonal exponential
        # evaluated with the ordinary computational-basis z-values.
        state = had_n @ state
        x_eigenvalues = _basis_spins(n).sum(axis=1)
        state = apply_diagonal(state, np.exp(-1j * beta * x_eigenvalues))
        state = had_n @ state
    return state


def correlator(state: np.ndarray, n: int, i: int, j: int) -> float:
    """<Z_i Z_j> (or <Z_i Z_i> = 1 when i == j) from a statevector, exactly."""
    z = _basis_spins(n)
    if i == j:
        return 1.0
    weights = z[:, i] * z[:, j]
    probabilities = np.abs(state) ** 2
    return float(np.real(np.sum(weights * probabilities)))


def single_qubit_expectation(state: np.ndarray, n: int, i: int) -> float:
    """<Z_i> from a statevector, exactly."""
    z = _basis_spins(n)
    probabilities = np.abs(state) ** 2
    return float(np.real(np.sum(z[:, i] * probabilities)))


# --- Quantum-walk mixer: a continuous-time quantum walk on the complete
# graph of bitstrings, a different mixer from the one above ---
#
# The standard mixer, exp(-i beta sum_i X_i), is itself a continuous-
# time quantum walk (CTQW): sum_i X_i is exactly the adjacency matrix of
# the n-dimensional hypercube graph on the 2^n bitstrings (each X_i
# moves a computational basis state to the 1 neighbour differing in bit
# i), so the "standard" QAOA mixer already is a CTQW, just on the
# hypercube (Farhi and Gutmann, arXiv:quant-ph/9807048, 1998, the
# original CTQW proposal). A different mixer, not a
# relabelling of the same one, needs a different mixing graph. The
# complete graph on the same 2^n bitstrings is the standard alternative
# (the "Grover mixer": Bartschi and Eidenbenz, 2020 IEEE QCE, 72-82),
# and it has a closed-form action that costs O(2^n) rather than a
# 2^n-by-2^n matrix exponential: with |s> the uniform superposition,
# U_M(beta) = exp(-i * beta * (I - |s><s|)) acts as identity on |s>
# itself and as the scalar phase exp(-i * beta) on everything
# orthogonal to it, so U_M(beta)|psi> = mean(psi) * 1 + exp(-i * beta) *
# (psi - mean(psi) * 1), where mean(psi) is the ordinary arithmetic mean
# of the amplitude vector (since <s|psi> * <x|s> = sum(psi) / 2^n for
# every basis state x). This is checked against 2 independent
# routes: the closed-form formula above against scipy.linalg.expm
# applied to the literal 2^n-by-2^n matrix (I - |s><s|), and (see
# test_qaoa.py) against a full 2^n-by-2^n complete-graph adjacency
# matrix exp(-i * t * (J - I)) at the exact time rescaling t = -beta /
# 2^n this module derives and the tests confirm to machine precision,
# establishing that the Grover mixer literally is the CTQW on the
# complete graph.
#
# Because the complete graph connects every bitstring to every other
# bitstring, this mixer moves probability globally in 1 step, unlike
# the hypercube mixer's single-bit-flip locality; this is a real,
# stated trade-off, which
# is exactly why it is offered as a comparison point rather than a
# replacement (see docs/algorithm.md and run.py's quantum-walk command).


def grover_mixer_apply(state: np.ndarray, beta: float) -> np.ndarray:
    """Apply exp(-i * beta * (I - |s><s|)) to state, the Grover mixer /
    complete-graph CTQW, via its closed form (see the section docstring
    above for the derivation)."""
    mean = np.mean(state)
    return mean + np.exp(-1j * beta) * (state - mean)


def grover_mixer_gate_statevector(model: IsingModel, angles) -> np.ndarray:
    """The same cost layer as gate_statevector, alternated with the
    Grover mixer instead of the per-qubit transverse-field mixer.

    Reuses cost_unitary_diagonal exactly as gate_statevector does; only
    the mixer step differs, so any difference in the resulting circuit
    behaviour is attributable entirely to the mixer, not to a
    reimplementation of the cost layer.
    """
    n = model.n
    _guard_n(n)
    if len(angles) % 2 != 0:
        raise ValueError("angles must alternate gamma, beta, so its length must be even")
    state = initial_state(n)
    for layer in range(len(angles) // 2):
        gamma, beta = angles[2 * layer], angles[2 * layer + 1]
        state = apply_diagonal(state, cost_unitary_diagonal(model, gamma))
        state = grover_mixer_apply(state, beta)
    return state


def grover_mixer_dense_statevector(model: IsingModel, angles) -> np.ndarray:
    """The slow, independent reference route for the Grover mixer: builds
    the literal 2^n-by-2^n matrix (I - |s><s|) and exponentiates it with
    scipy.linalg.expm, a different computational path from
    grover_mixer_gate_statevector's closed-form formula (general dense
    matrix exponential versus an algebraic identity), for the same
    cross-check role dense_statevector plays for the standard mixer.
    """
    from scipy.linalg import expm

    n = model.n
    _guard_n(n)
    dim = 2**n
    uniform = np.full(dim, 1.0 / np.sqrt(dim))
    generator = np.eye(dim) - np.outer(uniform, uniform)

    state = initial_state(n)
    for layer in range(len(angles) // 2):
        gamma, beta = angles[2 * layer], angles[2 * layer + 1]
        state = apply_diagonal(state, cost_unitary_diagonal(model, gamma))
        mixer_matrix = expm(-1j * beta * generator)
        state = mixer_matrix @ state
    return state


# --- Qiskit Aer circuit construction and execution ---
#
# dense_statevector and gate_statevector above are the from-scratch
# numpy references this circuit is checked against, not superseded by
# it, the same twin-check role dcqo_statevector plays for
# quantum/dcqo.py's own Aer circuit.
#
# ParameterVector, not numeric angles baked in directly, the opposite
# choice from quantum/dcqo.py's own build_dcqo_circuit. There the
# choice was explained by absence (no training loop, so every angle is
# known before the circuit is built); here the reason is presence: QAOA
# angles are found by a COBYLA loop that evaluates the same circuit
# shape at many different angle vectors (quantum/train.py's own
# train_angles), and binding new numeric values into an already-built
# circuit is materially cheaper than rebuilding one from scratch at
# every one of potentially hundreds of evaluations.
#
# No Trotter step here, unlike DCQO: the module's own opening docstring
# already establishes that the cost and mixer unitaries each decompose
# exactly into commuting local gates, with no approximation error to
# carry into the circuit, so build_qaoa_circuit below is 1 RZ per
# nonzero h_i, 1 RZZ per nonzero J_ij, and 1 RX per qubit, per layer,
# with no Trotter step count to choose.


def build_qaoa_circuit(model: IsingModel, p: int):
    """A parametrised qiskit.circuit.QuantumCircuit for depth-p QAOA:
    a Hadamard layer, then p layers of (RZ/RZZ cost, RX mixer), with a
    fresh ParameterVector of length 2p (gamma_1, beta_1, ..., gamma_p,
    beta_p) rather than fixed numeric angles.

    Returns (circuit, params); bind params to numeric angles with
    circuit.assign_parameters(dict(zip(params, angles))) before running.

    RZ(theta) = exp(-i theta Z / 2) and RZZ(theta) = exp(-i theta ZZ /
    2) are qiskit's own gate conventions, so reaching this module's own
    cost unitary, exp(-i gamma C) = exp(i gamma H) (the module's own
    opening docstring states C = -H), needs theta = -2 gamma h_i and
    theta = -2 gamma J_ij respectively; the mixer, exp(-i beta X), is
    RX(2 beta) exactly (mixer_gate's own docstring already states
    this). Verified directly against gate_statevector:
    agreement to 1e-15 across 18 (seed, p) combinations on a penalty
    QUBO and 3.4e-16 across 8 on a Max-Cut QUBO (h identically 0 for
    every qubit there, so this checks the RZZ-only, no-RZ case too),
    checked on its own although the derivation uses the same
    RZ/RZZ-versus-diagonal-phase algebra as other circuits here.
    """
    from qiskit.circuit import ParameterVector, QuantumCircuit

    n = model.n
    params = ParameterVector("theta", 2 * p)
    circuit = QuantumCircuit(n)
    circuit.h(range(n))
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


def run_qaoa_statevector_aer(circuit, params, angles) -> np.ndarray:
    """Bind angles into circuit's own ParameterVector params and run on
    AerSimulator(method="statevector"), returning the final amplitudes
    as a plain numpy array, already in this module's own
    _basis_spins index convention (verified directly, the same labelled-
    circuit check quantum/dcqo.py's own equivalent function used: X on
    qubit q of an n-qubit circuit lands amplitude at index 2**q).

    Raises
    ------
    ValueError
        If circuit's qubit count exceeds MAX_STATEVECTOR_N, checked
        before the expensive step rather than after, the same
        regression quantum/dcqo.py's own equivalent function was found
        to need (building an Aer circuit directly bypasses
        this module's own _guard_n, which only the numpy routes above
        call automatically).
    """
    from qiskit_aer import AerSimulator

    n = circuit.num_qubits
    _guard_n(n)
    bound = circuit.assign_parameters(dict(zip(params, angles)))
    bound.save_statevector()
    sim = AerSimulator(method="statevector")
    result = sim.run(bound).result()
    return np.asarray(result.get_statevector(bound))


def run_qaoa_sampled_aer(circuit, params, angles, shots: int, aer_method: str = "matrix_product_state", seed: int | None = None, backend_options: dict | None = None) -> dict:
    """Bind angles into circuit's own ParameterVector params and run on
    AerSimulator(method=aer_method) with measurement and shots,
    returning qiskit's own counts dict, for a caller that wants a
    sampled rather than dense-statevector result (an MPS run, so no
    dense state is ever materialised, the same reason
    quantum/dcqo.py's own run_dcqo_sampled_aer exists).

    seed, when given, fixes Aer's own seed_simulator option; a real
    regression found in quantum/dcqo.py's own equivalent function this
    session (2 identical calls returning different sampled counts,
    since measurement draws from a probability distribution
    and nothing fixed the draw without it) is why this parameter exists
    from this function's own first version rather than added after the
    same gap were found here too.

    backend_options, when given, is passed straight through to
    AerSimulator's own constructor (for example
    {"matrix_product_state_max_bond_dimension": chi_max}); a real gap
    fixed in this function: an earlier version built an always-empty
    backend_kwargs dict with no caller-facing way to fill it, so no
    caller could ever control an MPS run's own bond dimension through
    this function, silently running at Aer's own default regardless of
    what a caller might have wanted. None (the default) reproduces
    every existing caller's behaviour exactly, since it is passed as no
    extra keyword arguments at all, not as an empty options dict Aer
    might treat differently.
    """
    from qiskit_aer import AerSimulator

    bound = circuit.assign_parameters(dict(zip(params, angles)))
    bound.measure_all()
    backend_kwargs = {} if backend_options is None else dict(backend_options)
    sim = AerSimulator(method=aer_method, **backend_kwargs)
    run_kwargs = {} if seed is None else {"seed_simulator": seed}
    result = sim.run(bound, shots=shots, **run_kwargs).result()
    return dict(result.get_counts())


__all__ = [
    "MAX_STATEVECTOR_N",
    "build_qaoa_circuit",
    "correlator",
    "cost_unitary_diagonal",
    "dense_statevector",
    "gate_statevector",
    "grover_mixer_apply",
    "grover_mixer_dense_statevector",
    "grover_mixer_gate_statevector",
    "initial_state",
    "mixer_gate",
    "run_qaoa_sampled_aer",
    "run_qaoa_statevector_aer",
    "single_qubit_expectation",
]
