"""The solver-spec registry: one declarative record per backend, the
solver-side twin of problems/classes.py.

Each backend is described once: what kind of method it is, which solve
engines it serves, whether it is deterministic, whether it consumes the
qubit budget, which optional extra it needs, which tunable parameters
it takes and their defaults (every default read from qoregraph.parameters,
the single source of truth, never restated as a number here), and the
1-sentence note stating any restriction with its reason. The CLI help,
the compare command's seed policy, and the documentation all read these
records, and tests/test_specs.py pins this registry equal to the
dispatcher's own lists and the problem-class registry's backend sets,
so a backend added in one place and not the others fails a test.

Records carry data only, never callables; the dispatch module owns the
calls. A spec whose uses_qubit_budget is True is excluded from the
unattended sweep defaults, with the reason stated on the record: the
no-reduction arm of a large instance exceeds the default budget, and an
unattended sweep must not die on a stated contract; naming the backend
explicitly includes it, and the matrix records an over-budget cell as
skipped rather than failing the sweep.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from qoregraph.problems.classes import DCQO_AVAILABLE
from qoregraph.solvers.exact import MAX_EXACT_N
from qoregraph.parameters import (
    ADAPT_GRADIENT_THRESHOLD,
    ADAPT_MAX_ROUNDS,
    PAULICORR_EPOCHS,
    PAULICORR_LAYERS,
    PAULICORR_LEARNING_RATE,
    PAULICORR_ORDER,
    PAULICORR_STARTS,
    DCQO_BACKEND,
    DCQO_METHOD,
    DCQO_MPS_BOND_DIMENSION,
    DCQO_SCHEDULE_KIND,
    DCQO_SHOTS,
    DCQO_TIME_STEP,
    DCQO_TOTAL_TIME,
    QAOA_LAYERWISE_EVALUATIONS_PER_LAYER,
    ANNEAL_NUM_READS,
    ANNEAL_NUM_SWEEPS,
    MPS_CHI_MAX,
    MPS_DECODE_SAMPLES,
    MPS_TRAIN_MAX_EVALUATIONS,
    QAOA_DECODE_TOP_K,
    QAOA_SOLVER_DEPTH,
    QAOA_TRAIN_MAX_EVALUATIONS,
    SQA_TROTTER,
)


@dataclass(frozen=True)
class SolverSpec:
    """One backend, completely described. engines lists the solve paths
    the backend serves ("independent_set", "maxcut"); parameters maps a
    tunable name to its default, read from qoregraph.parameters."""

    name: str
    kind: str
    description: str
    engines: tuple[str, ...]
    deterministic: bool
    uses_qubit_budget: bool
    requires_extra: str | None = None
    parameters: dict = field(default_factory=dict)
    note: str = ""
    fits_default_budget: bool = False
    max_vertices: int | None = None
    """The largest graph the backend accepts, for a backend with a hard
    size cap (brute-force, 2^n subsets); such a backend stays out of the
    unattended sweep defaults, since most committed instances exceed it."""
    """True for a budget-gated backend whose qubit count is not the
    variable count, so the no-reduction arm of every committed instance
    fits DEFAULT_QUBIT_BUDGET and the backend belongs in the unattended
    sweep defaults; paulicorr is the 1 such backend."""


SOLVER_SPECS: dict[str, SolverSpec] = {
    spec.name: spec
    for spec in (
        SolverSpec(
            name="brute-force",
            kind="exact",
            description="exhaustive search over every subset of vertices, the reference every other solver is checked against",
            engines=("independent_set", "maxcut", "coverage"),
            deterministic=True,
            uses_qubit_budget=False,
            max_vertices=MAX_EXACT_N,
            note="2^n subsets, so it refuses a graph above 22 vertices (solvers/exact.py, MAX_EXACT_N); run it on a reduced kernel or a small instance",
        ),
        SolverSpec(
            name="greedy",
            kind="constructive heuristic",
            description="minimum-degree greedy independent set",
            engines=("independent_set",),
            deterministic=True,
            uses_qubit_budget=False,
        ),
        SolverSpec(
            name="greedy-weight",
            kind="constructive heuristic",
            description="weighted greedy independent set (GWMIN, Sakai, Togasaki, and Yamazaki 2003), ordering by w(v) / (deg(v) + 1)",
            engines=("independent_set",),
            deterministic=True,
            uses_qubit_budget=False,
            note="reduces exactly to greedy on an unweighted instance, where the ratio is monotone in degree alone; the 2 are separate names so a weighted comparison reports the floor its own objective defines",
        ),
        SolverSpec(
            name="highs",
            kind="exact",
            description="MILP via HiGHS (scipy.optimize.milp); exact bitmask engine for Max-Cut below the size cap, local search past it",
            engines=("independent_set", "maxcut", "coverage"),
            deterministic=True,
            uses_qubit_budget=False,
            note="no MILP formulation of Max-Cut is implemented; pipeline._solve_maxcut states the fallback where it happens",
        ),
        SolverSpec(
            name="local-search",
            kind="local search",
            description="single-flip local search on the cut",
            engines=("maxcut",),
            deterministic=False,
            uses_qubit_budget=False,
        ),
        SolverSpec(
            name="vector-program",
            kind="relaxation",
            description="Burer-Monteiro low-rank relaxation over the Goemans-Williamson SDP, rounded",
            engines=("maxcut",),
            deterministic=False,
            uses_qubit_budget=False,
            note="Max-Cut only: no analogous relaxation of the independent-set objective is implemented in this version",
        ),
        SolverSpec(
            name="dwave-tabu",
            kind="tabu search",
            description="D-Wave tabu sampler on the QUBO (dwave-samplers)",
            engines=("independent_set", "maxcut", "coverage"),
            deterministic=False,
            uses_qubit_budget=False,
            parameters={"num_reads": ANNEAL_NUM_READS},
        ),
        SolverSpec(
            name="openjij-sa",
            kind="simulated annealing",
            description="OpenJij classical simulated annealing on the QUBO",
            engines=("independent_set", "maxcut", "coverage"),
            deterministic=False,
            uses_qubit_budget=False,
            parameters={"num_reads": ANNEAL_NUM_READS, "num_sweeps": ANNEAL_NUM_SWEEPS},
        ),
        SolverSpec(
            name="openjij-sqa",
            kind="simulated quantum annealing",
            description="OpenJij path-integral simulated quantum annealing on the QUBO",
            engines=("independent_set", "maxcut", "coverage"),
            deterministic=False,
            uses_qubit_budget=False,
            parameters={
                "num_reads": ANNEAL_NUM_READS,
                "num_sweeps": ANNEAL_NUM_SWEEPS,
                "trotter": SQA_TROTTER,
            },
        ),
        SolverSpec(
            name="pi-gnn",
            kind="machine learning",
            description="Schuetz, Brubaker, and Katzgraber's physics-inspired graph neural network, trained per instance",
            engines=("independent_set", "maxcut"),
            deterministic=False,
            uses_qubit_budget=False,
            requires_extra="gnn",
            note='needs PyTorch (pip install -e ".[gnn]"); excluded from unattended sweep defaults so a plain install never dies on it',
        ),
        SolverSpec(
            name="qaoa",
            kind="quantum circuit (emulated)",
            description="depth-p QAOA statevector solve of the QUBO, CVaR-trained angles, best of the top-k most probable bitstrings",
            engines=("independent_set", "maxcut", "coverage"),
            deterministic=False,
            uses_qubit_budget=True,
            parameters={
                "p": QAOA_SOLVER_DEPTH,
                "max_evaluations": QAOA_TRAIN_MAX_EVALUATIONS,
                "top_k": QAOA_DECODE_TOP_K,
            },
            note="consumes 1 qubit per variable and refuses inputs above --qubit-budget; excluded from unattended sweep defaults because the no-reduction arm of a large instance exceeds the default budget, and included the moment it is named explicitly, with over-budget matrix cells recorded as skipped",
        ),
        SolverSpec(
            name="qaoa-warm",
            kind="quantum circuit (emulated)",
            description="depth-p QAOA started from the LP relaxation of the independent-set problem (each qubit rotated to its fractional LP value), CVaR-trained angles, standard transverse-field mixer",
            engines=("independent_set",),
            deterministic=False,
            uses_qubit_budget=True,
            parameters={
                "p": QAOA_SOLVER_DEPTH,
                "max_evaluations": QAOA_TRAIN_MAX_EVALUATIONS,
                "top_k": QAOA_DECODE_TOP_K,
            },
            note="Egger, Marecek, and Woerner, Quantum 5, 479 (2021); the warm-start-specific mixer of that paper is not implemented, the standard mixer is used",
        ),
        SolverSpec(
            name="qaoa-layerwise",
            kind="quantum circuit (emulated)",
            description="depth-p QAOA whose angles are trained 1 layer at a time, every earlier layer frozen",
            engines=("independent_set", "maxcut", "coverage"),
            deterministic=True,
            uses_qubit_budget=True,
            parameters={
                "p": QAOA_SOLVER_DEPTH,
                "max_evaluations_per_layer": QAOA_LAYERWISE_EVALUATIONS_PER_LAYER,
                "top_k": QAOA_DECODE_TOP_K,
            },
            note="same ansatz and same objective as qaoa, differing only in the training schedule, so the pair measures what the schedule buys; every round starts at angles 0, which reproduces the previous depth exactly, so the score cannot fall with depth and no random start is drawn",
        ),
        SolverSpec(
            name="dcqo",
            kind="quantum circuit (Qiskit Aer)",
            description="Trotterised counterdiabatic anneal, built as a real qiskit.QuantumCircuit "
                        "and run on Qiskit Aer; method chooses the counterdiabatic ansatz "
                        "(local_y, full_yz, uniform_exact) and backend chooses the Aer simulation "
                        "method (statevector, decoded from the dense amplitudes; mps, decoded from "
                        "sampled counts so no dense state is ever materialised)",
            engines=("independent_set", "maxcut", "coverage"),
            deterministic=True,
            uses_qubit_budget=True,
            parameters={
                "total_time": DCQO_TOTAL_TIME,
                "time_step": DCQO_TIME_STEP,
                "top_k": QAOA_DECODE_TOP_K,
                "method": DCQO_METHOD,
                "schedule_kind": DCQO_SCHEDULE_KIND,
                "backend": DCQO_BACKEND,
                "shots": DCQO_SHOTS,
                "mps_bond_dimension": DCQO_MPS_BOND_DIMENSION,
            },
            note="the 1 circuit backend with no optimiser, on local_y and full_yz: the angles come "
                 "from the schedule, so the result does not move between runs and the knobs are "
                 "physical. local_y's coefficient is proportional to the local field, so it is active "
                 "on the penalty QUBO and identically 0 on Max-Cut, where the linear part cancels; "
                 "full_yz's 2-body term is active whenever any quadratic coupling exists, independent "
                 "of the local field, so it is not inert on Max-Cut. quantum/dcqo.py's own docstring "
                 "records that full_yz's operator-norm optimality does not guarantee better tracking "
                 "on this package's top-of-spectrum convention, measured directly rather than assumed.",
        ),
        SolverSpec(
            name="adapt-qaoa",
            kind="quantum circuit (emulated)",
            description="circuit grown 1 layer at a time, each mixer chosen by its energy gradient from a pool of single-qubit X and Y operators and the uniform transverse field",
            engines=("independent_set", "maxcut", "coverage"),
            deterministic=True,
            uses_qubit_budget=True,
            parameters={
                "max_rounds": ADAPT_MAX_ROUNDS,
                "gradient_threshold": ADAPT_GRADIENT_THRESHOLD,
                "top_k": QAOA_DECODE_TOP_K,
            },
            note="the operator sequence is part of the answer and is carried on the result; ties in the gradient score break to the lowest pool index and every round trains from angles 0, so the growth takes no seed",
        ),
        SolverSpec(
            name="qaoa-mps",
            kind="quantum circuit (emulated, tensor network)",
            description="depth-p QAOA emulated as a TeNPy matrix-product state, expectation-trained angles, best of the sampled bitstrings",
            engines=("independent_set", "maxcut", "coverage"),
            deterministic=False,
            uses_qubit_budget=True,
            requires_extra="tn",
            parameters={
                "p": QAOA_SOLVER_DEPTH,
                "chi_max": MPS_CHI_MAX,
                "max_evaluations": MPS_TRAIN_MAX_EVALUATIONS,
                "n_samples": MPS_DECODE_SAMPLES,
            },
            note='needs TeNPy (pip install -e ".[tn]") and consumes 1 qubit per variable like qaoa; its reach is set by the bond dimension chi_max rather than by the statevector cap, at the cost of truncation the emulation reports',
        ),
        SolverSpec(
            name="paulicorr",
            kind="quantum circuit (emulated)",
            description="Pauli correlation encoding: 1 k-body Pauli correlation per variable on about m^(1/k) qubits, brickwork circuit trained by Adam on the tanh-relaxed QUBO objective with the paper's regulariser, signs read out through 3 measurement settings, then the paper's single-flip pass; best over an alpha sweep and random starts (Sciorilli et al., Nat. Commun. 16, 476, 2025)",
            engines=("independent_set", "maxcut", "coverage"),
            deterministic=False,
            uses_qubit_budget=True,
            fits_default_budget=True,
            parameters={
                "order": PAULICORR_ORDER,
                "layers": PAULICORR_LAYERS,
                "starts": PAULICORR_STARTS,
                "epochs": PAULICORR_EPOCHS,
                "learning_rate": PAULICORR_LEARNING_RATE,
            },
            note='the 1 circuit backend whose qubit count is about m^(1/k) rather than m, so every committed instance fits the default budget of 16 qubits at order 2 or 3 without reduction and it sits in the unattended sweep defaults (jax is a direct dependency); its budget error names the order that would have been needed; a default run is 10 starts times an alpha sweep, minutes on the largest committed instances',
        ),
    )
    if DCQO_AVAILABLE or spec.name != "dcqo"
}

SOLVER_NAMES = tuple(SOLVER_SPECS)


def solver_spec(name: str) -> SolverSpec:
    """The registry lookup.

    Raises
    ------
    ValueError
        If name is not a known backend, naming the allowed set.
    """
    try:
        return SOLVER_SPECS[name]
    except KeyError:
        raise ValueError(f"solver must be one of {SOLVER_NAMES}, got {name!r}") from None


__all__ = ["SOLVER_NAMES", "SOLVER_SPECS", "SolverSpec", "solver_spec"]
