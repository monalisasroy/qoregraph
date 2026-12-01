"""Every tunable default, defined once.

A default that lives beside its function drifts: 2 modules grow 2
opinions of the same sweep budget, and the CLI help text becomes a
third. This module is the single source of truth for every default a
caller can override, and the modules that consume a value import it
from here; the CLI reads the same names, so the help text, the code,
and the documentation cannot disagree about a default.

What does not live here: a measured constant that is part of a module's
own verified finding stays in that module with its measurement note,
and this file points to it rather than restating the number without its
justification. The 1 current case is SQA_TROTTER, whose value 8 was
measured against exact optima in solvers/openjij_solver.py; the value
is defined here so every consumer reads 1 name, and the measurement
note that defends it stays with the module that made it.
"""

from __future__ import annotations

# The qubit budget: the largest problem, in vertices, a quantum-circuit
# backend is allowed to attempt. This is the contract the pipeline
# enforces where such a backend starts: the pre-processing stage's job
# is to bring the kernel at or below this size, and a kernel that still
# exceeds it is a stated failure with the numbers in the message, never
# a silent fallback. The default sits below MAX_STATEVECTOR_N (22, the
# emulation cap in quantum/qaoa.py) because the budget models a device
# or time constraint, not the emulator's memory ceiling; the 2 limits
# are checked separately and named separately when hit.
DEFAULT_QUBIT_BUDGET = 16

# The qaoa solver backend (solvers/qaoa_solver.py).
QAOA_SOLVER_DEPTH = 1
QAOA_TRAIN_MAX_EVALUATIONS = 200
QAOA_DECODE_TOP_K = 64
QAOA_LAYERWISE_EVALUATIONS_PER_LAYER = 60

# DCQO. total_time is the lever at these sizes: the supplied study
# measured the optimal-solution mass rise by a factor of 8.3 when it
# went from 2.0 to 4.0 at 22 qubits, while the Trotter step count
# fell. 2.0 is kept as the default so a first run is quick, and the
# knob is exposed rather than buried. method, schedule_kind, and
# backend name this backend's original, already-tested behaviour
# (local-Y counterdiabatic term, sin-squared schedule, dense-
# statevector Aer simulation), kept as the default so a caller that
# passes none of them keeps its existing result exactly. DCQO_SHOTS is
# the sample count for backend="mps", which decodes from sampled
# counts rather than a dense statevector; 2048 matched the
# statevector route's own argmax exactly on every instance tried this
# session (see quantum/dcqo.py's own verification record).
# DCQO_MPS_BOND_DIMENSION was None (Aer's own default, effectively
# uncapped) through version 0.4.1, on the reasoning that a fixed chi
# is an accuracy claim, not a setting, matching the qaoa-mps route's
# own stated principle. Measured evidence overturned that reasoning
# for this specific backend rather than merely qualifying it: swept
# against 8, 16, 32, and 64 on 5 committed instances spanning both
# engines this package dispatches (gridnet_n16_mu3_s1_w, coverage,
# n = 16; gridnet_n24_mu5_s1_w, coverage, n = 24; wflo_rect_20_w and
# wflo_rect_40_w, independent-set, n = 20 and 40; cats_match_s,
# independent-set, n = 73), the uncapped default was never the fastest
# and never the most accurate on any of the 5, was slower than every
# capped run measured, and hung past a 75-second bound on 3 of the 5
# (2 of 3 identical repeats on the first alone); 8 was the fastest
# result on every single instance and was tied for the best value or
# the outright best value on every single instance, confirmed stable
# across 3 repeats on 1 instance (identical value and closely matching
# time each time). --mps-bond-dimension overrides this default from the
# CLI, including back to the old uncapped behaviour by name, for a
# caller with reason to want it.
DCQO_TOTAL_TIME = 2.0
DCQO_TIME_STEP = 0.2
DCQO_METHOD = "local_y"
DCQO_SCHEDULE_KIND = "sin_squared"
DCQO_BACKEND = "statevector"
DCQO_SHOTS = 2048
DCQO_MPS_BOND_DIMENSION = 8

# ADAPT-QAOA. 4 rounds is 4 cost layers and 4 mixers, comparable in
# depth with the qaoa backend at p = 4 and affordable inside the
# qubit budget. The threshold stops the growth when no candidate
# moves the energy.
ADAPT_MAX_ROUNDS = 4
ADAPT_GRADIENT_THRESHOLD = 1e-8
ADAPT_MAX_EVALUATIONS_PER_ROUND = 60

# The qaoa-mps solver backend (solvers/mps_solver.py). Each value is the
# smallest that measured as reliable across the sweep recorded here: at
# chi 64 the matrix-product state is exact through n = 12
# (the half-chain dimension caps at 2^6, below the cap); 20 training
# evaluations with 32 decode samples reached the exact optimum after
# repair on 20 of 20 (4 random graphs, n 6 to 10, 5 seeds each), and 16
# with 16 missed 2 of 20 on the same sweep, so the next size down
# measured as unreliable.
MPS_CHI_MAX = 64
MPS_TRAIN_MAX_EVALUATIONS = 20
MPS_DECODE_SAMPLES = 32

# CVaR training (quantum/train.py).
CVAR_ALPHA = 0.25

# Annealing backends (solvers/openjij_solver.py, solvers/dwave_tabu.py).
ANNEAL_NUM_READS = 10
ANNEAL_NUM_SWEEPS = 1000
SQA_TROTTER = 8  # measured against exact optima: see solvers/openjij_solver.py

# The compare command's seed sweep for stochastic backends.
MATRIX_SEED_COUNT = 5

# Instance loading (problems/instances.py).
DEFAULT_SEED = 1
DEFAULT_REFORMULATION = "penalty"
DEFAULT_SOLVER = "highs"


# The paulicorr solver backend (solvers/paulicorr_solver.py, quantum/
# paulicorr.py): Pauli correlation encoding, about m^(1/k) qubits for
# m variables. The defaults are the settings most likely to reach the
# best answer the method gives, per the maintainer's standing rule for
# this package, so a weaker run is an explicit choice. PAULICORR_ORDER
# None means the lowest order whose qubit need fits the budget;
# PAULICORR_LAYERS None means the depth rule in quantum/paulicorr.py.
# The alpha multipliers, beta, and the stopping rule are the paper's
# (Sciorilli et al., Nat. Commun. 16, 476, 2025), with 5.5 n added at
# order 4 and above from the authors' released example, where the
# paper's printed rule saturates the tanh. PAULICORR_STARTS is the
# paper's number of initialisations.
PAULICORR_ORDER = None
PAULICORR_LAYERS = None
PAULICORR_STARTS = 10
PAULICORR_EPOCHS = 5000
PAULICORR_LEARNING_RATE = 0.02
PAULICORR_ALPHA_MULTIPLIERS_LOW_ORDER = (1.5, 3.0)
PAULICORR_ALPHA_MULTIPLIERS_HIGH_ORDER = (1.5, 3.0, 5.5)
PAULICORR_BETA = 0.5
PAULICORR_DEPTH_FACTOR = 1.05
PAULICORR_STOP_PATIENCE = 50
PAULICORR_STOP_TOLERANCE = 0.01
PAULICORR_SCALE_SAMPLES = 32

__all__ = [
    "ANNEAL_NUM_READS",
    "ANNEAL_NUM_SWEEPS",
    "CVAR_ALPHA",
    "DEFAULT_QUBIT_BUDGET",
    "DEFAULT_REFORMULATION",
    "DEFAULT_SEED",
    "DEFAULT_SOLVER",
    "MATRIX_SEED_COUNT",
    "MPS_CHI_MAX",
    "MPS_DECODE_SAMPLES",
    "MPS_TRAIN_MAX_EVALUATIONS",
    "ADAPT_GRADIENT_THRESHOLD",
    "ADAPT_MAX_EVALUATIONS_PER_ROUND",
    "ADAPT_MAX_ROUNDS",
    "DCQO_BACKEND",
    "DCQO_METHOD",
    "DCQO_MPS_BOND_DIMENSION",
    "DCQO_SCHEDULE_KIND",
    "DCQO_SHOTS",
    "DCQO_TIME_STEP",
    "DCQO_TOTAL_TIME",
    "QAOA_DECODE_TOP_K",
    "QAOA_LAYERWISE_EVALUATIONS_PER_LAYER",
    "QAOA_SOLVER_DEPTH",
    "QAOA_TRAIN_MAX_EVALUATIONS",
    "SQA_TROTTER",
    "PAULICORR_ALPHA_MULTIPLIERS_HIGH_ORDER",
    "PAULICORR_ALPHA_MULTIPLIERS_LOW_ORDER",
    "PAULICORR_BETA",
    "PAULICORR_DEPTH_FACTOR",
    "PAULICORR_EPOCHS",
    "PAULICORR_LAYERS",
    "PAULICORR_LEARNING_RATE",
    "PAULICORR_ORDER",
    "PAULICORR_SCALE_SAMPLES",
    "PAULICORR_STARTS",
    "PAULICORR_STOP_PATIENCE",
    "PAULICORR_STOP_TOLERANCE",
]
