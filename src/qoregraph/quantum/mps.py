"""QAOA circuit emulation as a matrix-product state, through TeNPy.

The statevector routes in qaoa.py store all 2^n amplitudes, so their
reach ends at MAX_STATEVECTOR_N. This module emulates the same circuit
as a matrix-product state (MPS) whose memory is set by the bond
dimension chi rather than by 2^n, so its reach is set by how much
entanglement the circuit builds instead of by the qubit count. At full
bond dimension the MPS is the exact state, and the tests pin the 2
routes equal there; below full bond dimension the state is truncated,
an approximation whose size TeNPy reports and this module returns
rather than hides.

The circuit is the 1 QAOA circuit qaoa.py defines, applied to the 1
IsingModel qubo_to_ising produces, so the 2 emulation routes share
their conventions by construction rather than by parallel maintenance:
the cost layer is a product of single-site Z phases (from h) and
2-site ZZ phases (from J), exact because every cost term is diagonal;
the mixer is the single-site rotation exp(-i * beta * X) on every
qubit, exact because every X term is local. Neither layer introduces
Trotter error, for the same commuting-structure reason qaoa.py's
module docstring states.

A ZZ phase between qubits that are not adjacent on the chain is
applied through a swap network: the right qubit is swapped site by
site until it neighbours the left one, the 2-site diagonal gate is
applied there, and the swaps are undone. Each swap is a 2-site gate
and is where truncation happens, so the cost of an edge grows with
the chain distance between its endpoints; this is a property of the
emulation's 1-dimensional layout, not a claim about hardware routing,
and the un-routed depth accounting in quantum/budget.py is unchanged
by it.

Basis conventions, checked against this package's own ground truth
(qaoa._basis_spins) in tests/test_mps.py before anything here was
trusted: MPS site q is qubit q; TeNPy's SpinHalfSite orders its local
basis (up, down) with Sigmaz = diag(+1, -1), which matches qubit bit
0 mapping to z = +1, so local basis index 1 means x_q = 1 means
vertex q chosen, the same reading qaoa_solver.py decodes with.

TeNPy is an optional dependency (pip install -e ".[tn]"); it is
imported inside the functions that need it, so importing this module
costs nothing without it and only calling it raises. Library citation:
Hauschild and Pollmann, SciPost Phys. Lect. Notes 5 (2018), doi
10.21468/SciPostPhysLectNotes.5.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qoregraph.quantum.ising import IsingModel

_Z_DIAGONAL = np.array([1.0, -1.0])


def _require_tenpy():
    """Import and return the 3 TeNPy names this module uses, raising
    ImportError with the install command if TeNPy is absent."""
    try:
        from tenpy.linalg import np_conserved as npc
        from tenpy.networks.mps import MPS
        from tenpy.networks.site import SpinHalfSite
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            'the qaoa-mps backend needs TeNPy, an optional dependency: '
            'pip install -e ".[tn]" (or plain "pip install physics-tenpy") and try again'
        ) from exc
    return npc, MPS, SpinHalfSite


@dataclass(frozen=True)
class MPSState:
    """The emulated state and the truncation it cost.

    psi is the TeNPy MPS; truncation_error is the total truncation
    weight TeNPy accumulated over every swap of the run, 0.0 at full
    bond dimension, and the honest size of the approximation below it.
    """

    psi: object
    truncation_error: float

    @property
    def max_bond_dimension(self) -> int:
        return int(max(self.psi.chi)) if len(self.psi.chi) else 1


def mps_qaoa_state(model: IsingModel, angles, chi_max: int, svd_min: float = 1e-14) -> MPSState:
    """Emulate the QAOA circuit on model at the given angles as an MPS
    with bond dimension capped at chi_max.

    angles alternates gamma_1, beta_1, ..., gamma_p, beta_p, exactly as
    qaoa.gate_statevector reads them, and the circuit applied is the
    same one; the tests pin the 2 routes equal at full bond dimension.

    Raises
    ------
    ValueError
        If chi_max is not positive, or angles does not alternate in
        pairs.
    ImportError
        If TeNPy is not installed.
    """
    if chi_max < 1:
        raise ValueError(f"chi_max must be at least 1, got {chi_max}")
    if len(angles) % 2 != 0:
        raise ValueError("angles must alternate gamma, beta, so its length must be even")
    npc, MPS, SpinHalfSite = _require_tenpy()

    n = model.n
    sites = [SpinHalfSite(conserve=None) for _ in range(n)]
    plus = np.array([1.0, 1.0]) / np.sqrt(2.0)
    psi = MPS.from_product_state(sites, [plus] * n, bc="finite", dtype=complex, unit_cell_width=n)
    trunc_par = {"chi_max": int(chi_max), "svd_min": svd_min}
    truncation_error = 0.0

    def _single(qubit: int, matrix: np.ndarray) -> None:
        op = npc.Array.from_ndarray_trivial(matrix, labels=["p", "p*"])
        psi.apply_local_op(qubit, op, unitary=True)

    def _swap(bond: int) -> float:
        error = psi.swap_sites(bond, trunc_par=trunc_par)
        return float(getattr(error, "eps", error))

    for layer in range(len(angles) // 2):
        gamma, beta = angles[2 * layer], angles[2 * layer + 1]
        for qubit in range(n):
            if model.h[qubit] != 0.0:
                phases = np.exp(1j * gamma * model.h[qubit] * _Z_DIAGONAL)
                _single(qubit, np.diag(phases))
        for (left, right), coupling in sorted(model.J.items()):
            for bond in range(right - 1, left, -1):
                truncation_error += _swap(bond)
            pair_phases = np.exp(1j * gamma * coupling * np.outer(_Z_DIAGONAL, _Z_DIAGONAL))
            gate = np.zeros((2, 2, 2, 2), dtype=complex)
            for s0 in range(2):
                for s1 in range(2):
                    gate[s0, s1, s0, s1] = pair_phases[s0, s1]
            op2 = npc.Array.from_ndarray_trivial(gate, labels=["p0", "p1", "p0*", "p1*"])
            psi.apply_local_op(left, op2, unitary=True)
            # apply_local_op raises the bond it acts on and never
            # truncates it, so the chi cap must be re-imposed here; a
            # test caught a capped run exceeding its own chi_max at
            # exactly this bond before this call existed.
            truncation_error += float(psi.compress_svd(trunc_par).eps)
            for bond in range(left + 1, right):
                truncation_error += _swap(bond)
        cosine, sine = np.cos(beta), np.sin(beta)
        mixer = np.array([[cosine, -1j * sine], [-1j * sine, cosine]])
        for qubit in range(n):
            _single(qubit, mixer)

    return MPSState(psi=psi, truncation_error=truncation_error)


def mps_single_qubit_expectation(state: MPSState, qubit: int) -> float:
    """<Z_qubit> from the MPS, the counterpart of
    qaoa.single_qubit_expectation."""
    values = state.psi.expectation_value("Sigmaz", sites=[qubit])
    return float(np.real(values[0]))


def mps_correlator(state: MPSState, i: int, j: int) -> float:
    """<Z_i Z_j> (1.0 when i == j) from the MPS, the counterpart of
    qaoa.correlator."""
    if i == j:
        return 1.0
    value = state.psi.correlation_function("Sigmaz", "Sigmaz", sites1=[i], sites2=[j])[0, 0]
    return float(np.real(value))


def mps_energy(model: IsingModel, state: MPSState) -> float:
    """<H> from the MPS: offset + sum h_i <Z_i> + sum J_ij <Z_i Z_j>,
    the expected objective value of the emulated distribution, since
    H(z) equals the QUBO's f(x) exactly under qubo_to_ising's
    substitution."""
    total = model.offset
    for qubit in range(model.n):
        if model.h[qubit] != 0.0:
            total += model.h[qubit] * mps_single_qubit_expectation(state, qubit)
    for (i, j), coupling in model.J.items():
        total += coupling * mps_correlator(state, i, j)
    return float(total)


def mps_sample_bitstrings(state: MPSState, n_samples: int, seed: int) -> list[int]:
    """Draw n_samples basis-state indices from the MPS's own exact
    distribution, in the package's bit convention (bit q of the index
    is qubit q; bit set means vertex chosen).

    Sampling is sequential and exact per draw (TeNPy's
    sample_measurements), seeded, so the draw list is deterministic
    given the seed.

    Raises
    ------
    ValueError
        If n_samples is not positive.
    """
    if n_samples < 1:
        raise ValueError(f"n_samples must be at least 1, got {n_samples}")
    rng = np.random.default_rng(seed)
    indices: list[int] = []
    for _ in range(n_samples):
        outcomes, _amplitude = state.psi.sample_measurements(rng=rng)
        index = 0
        for qubit, local in enumerate(outcomes):
            if int(local) == 1:
                index |= 1 << qubit
        indices.append(index)
    return indices


# --- Aer's own MPS route, a 2nd engine for this module's 1 emulation
# concept, not a replacement for the TeNPy route above. Both compute
# the same object (an MPS emulation of the QAOA circuit, bond
# dimension capped at chi_max), the 2 engines checked directly against
# each other and against gate_statevector's own exact reference, not
# assumed equivalent because both call themselves an MPS.
#
# quantum/train.py's own exact_cvar needs the full 2^n probability
# vector, exactly what an MPS exists to avoid materialising, so this
# route trains on the expectation value <H> instead, computed directly
# from Qiskit Aer's own MPS-backed Estimator primitive rather than
# recovered from single-site marginals the way mps_energy above reads
# them from TeNPy's psi. Qiskit's Estimator computes an operator
# expectation from the state without ever forming it densely, the
# identical property TeNPy's own expectation_value/correlation_function
# calls have, so this is the same idea through a different library,
# not a different idea.
#
# Checked: correct (worst
# disagreement 3.2e-10 against gate_statevector's own single-qubit
# expectations and correlators, across 4 instances, general qubit
# pairs, not only adjacent ones); the combined-Hamiltonian-observable
# form used below (1 SparsePauliOp summing every h_i Z_i and J_ij
# Z_i Z_j term, rather than many separate observables manually summed)
# checked to agree with that separated form to the same tolerance;
# fast (tens of milliseconds per call, not the 60 to 120+ seconds a
# shot-sampled Aer MPS run cost the DCQO backend's own mps route at
# n = 16, since expectation-value computation from an MPS is a direct
# tensor contraction, not repeated sampling); and the bond-dimension
# cap truncates for real, not merely accepted and ignored, checked on
# a dense 10-vertex instance where chi_max = 1, 2, 4 gave visibly
# different, wrong answers (worst case 0.156 away from exact) while
# chi_max = 64 matched the exact numpy reference to 1.5e-12.


def build_mps_hamiltonian(model: IsingModel):
    """A single qiskit.quantum_info.SparsePauliOp representing H(z) - offset
    (the offset is a constant, added back separately by mps_energy_aer,
    not carried by a Pauli operator): 1 Z_i term per nonzero h_i, 1
    Z_i Z_j term per nonzero J_ij, in the same bit convention every
    other Aer circuit in this package uses (qubit q is the (n - 1 -
    q)-th character of the Pauli string, checked directly, beyond
    the single-qubit case).
    """
    from qiskit.quantum_info import SparsePauliOp

    n = model.n
    terms = []
    for i in range(n):
        if model.h[i] != 0.0:
            chars = ["I"] * n
            chars[n - 1 - i] = "Z"
            terms.append(("".join(chars), float(model.h[i])))
    for (i, j), Jij in model.J.items():
        if Jij != 0.0:
            chars = ["I"] * n
            chars[n - 1 - i] = "Z"
            chars[n - 1 - j] = "Z"
            terms.append(("".join(chars), float(Jij)))
    if not terms:
        terms = [("I" * n, 0.0)]
    return SparsePauliOp.from_list(terms)


def mps_energy_aer(model: IsingModel, circuit, params, angles, chi_max: int) -> float:
    """<H> = offset + sum h_i <Z_i> + sum J_ij <Z_i Z_j>, computed by
    Qiskit Aer's own MPS-backed EstimatorV2 rather than TeNPy
    (mps_energy above), the training objective mps_qaoa_solve_qubo's
    own Aer route trains, for the identical reason mps_energy exists:
    exact_cvar needs the full 2^n vector an MPS exists to avoid.

    circuit and params come from quantum.qaoa.build_qaoa_circuit, built
    once outside any training loop, the same reason every other Aer
    training route in this package builds its circuit once
    (quantum/train.py's own train_angles_aer docstring states this for
    the statevector case; the reasoning is identical here).

    Raises
    ------
    ValueError
        If chi_max is not positive.
    """
    if chi_max < 1:
        raise ValueError(f"chi_max must be at least 1, got {chi_max}")
    from qiskit_aer.primitives import EstimatorV2 as AerEstimatorV2

    bound = circuit.assign_parameters(dict(zip(params, angles)))
    hamiltonian = build_mps_hamiltonian(model)
    estimator = AerEstimatorV2(
        options={
            "backend_options": {
                "method": "matrix_product_state",
                "matrix_product_state_max_bond_dimension": int(chi_max),
            }
        }
    )
    job = estimator.run([(bound, [hamiltonian])])
    expectation = float(job.result()[0].data.evs[0])
    return expectation + float(model.offset)


__all__ = [
    "MPSState",
    "build_mps_hamiltonian",
    "mps_correlator",
    "mps_energy",
    "mps_energy_aer",
    "mps_qaoa_state",
    "mps_sample_bitstrings",
    "mps_single_qubit_expectation",
]
