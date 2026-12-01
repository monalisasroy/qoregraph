"""Train QAOA angles 1 layer at a time, freezing every layer already fixed.

The whole-vector trainer in train.py hands COBYLA all 2p angles at once.
That search space grows with depth, and the gradient of a wide,
unstructured ansatz falls off exponentially with the qubit count, so a
deep circuit trained jointly can stall on a plateau where no direction
improves. Layerwise training (Skolik, McClean, Mohseni, van der Smagt,
and Leib, Quantum Mach. Intell. 3, 5, 2021) avoids that by never
searching more than 2 angles at a time: round k optimises gamma_k and
beta_k with gamma_1..gamma_(k-1) and beta_1..beta_(k-1) held at the
values round k-1 fixed. It is the same schedule Angara, Rivera, Stege,
Muller, Shehzad, and Wagner use on hardware (arXiv:2604.25162), where
they train layer 1, fix those angles, train layer 2, and so on.

Each round starts from gamma_k = beta_k = 0, and that starting point is
what makes the ladder monotone. At angle 0 the cost unitary and the
mixer are both the identity, so the depth-k circuit at
(prefix, 0, 0) prepares exactly the depth-(k-1) state, and the round
can only move away from it by improving. The score therefore never
falls with depth, which is not a hope about the optimiser but a
property of the starting point, and tests/test_layerwise.py checks it
holds on every instance it runs.

What is traded away. The frozen prefix is never revisited, so a layer
fixed early cannot be corrected by a later round, and the ladder can
settle above what a joint search would reach from a lucky start. That
is the cost of the plateau mitigation, it is stated here rather than
left for a reader to discover, and it is measurable: the qaoa backend
trains jointly and the qaoa-layerwise backend trains by this schedule,
both through the same dispatcher on the same instance, so the ablation
matrix reports the difference rather than the choice being an
assumption.

The objective is the same exact CVaR that train.py scores, so the 2
trainers are comparable number for number.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from qoregraph.quantum.ising import IsingModel
from qoregraph.quantum.qaoa import build_qaoa_circuit
from qoregraph.quantum.train import DEFAULT_ALPHA, exact_cvar, exact_cvar_aer


@dataclass(frozen=True)
class LayerwiseResult:
    """The trained angles and the whole ladder that produced them.

    angles is the flat (gamma_1, beta_1, ..., gamma_p, beta_p) vector.
    cvar_by_depth[k - 1] is the score after round k, so the ladder is
    the record of what each added layer bought; it is non-decreasing by
    the argument in the module docstring. n_evaluations is the total
    objective count across every round, which is what makes the cost
    comparable with the joint trainer's single figure.
    """

    angles: np.ndarray
    cvar: float
    cvar_by_depth: tuple[float, ...]
    n_evaluations: int
    success: bool


def train_angles_layerwise(
    model: IsingModel,
    qubo,
    p: int,
    alpha: float = DEFAULT_ALPHA,
    seed: int = 1,
    max_evaluations_per_layer: int = 60,
) -> LayerwiseResult:
    """Train p layers in sequence, 2 angles per round, prefix frozen.

    seed is accepted and recorded but the schedule is deterministic:
    every round starts from (0, 0) by the monotonicity argument above,
    so no random start is drawn. The argument is kept in the signature
    so that every trainer in this package takes a seed and a caller
    switching between them changes 1 name.

    Raises
    ------
    ValueError
        If p is less than 1, or max_evaluations_per_layer is less than 1.
    """
    if p < 1:
        raise ValueError(f"p must be at least 1, got {p}")
    if max_evaluations_per_layer < 1:
        raise ValueError(
            f"max_evaluations_per_layer must be at least 1, got {max_evaluations_per_layer}"
        )
    del seed  # deterministic schedule; see the docstring

    fixed: list[float] = []
    ladder: list[float] = []
    total_evaluations = 0
    every_round_converged = True

    for _round in range(p):
        prefix = list(fixed)
        count = 0

        def negative_cvar(pair, prefix=prefix):
            nonlocal count
            count += 1
            return -exact_cvar(model, qubo, np.array(prefix + list(pair)), alpha)

        result = minimize(
            negative_cvar,
            np.zeros(2),
            method="COBYLA",
            options={"maxiter": max_evaluations_per_layer},
        )
        total_evaluations += count
        every_round_converged = every_round_converged and bool(result.success)

        # Never accept a round that scored below the state it started
        # from. COBYLA can return its last trial rather than its best,
        # and (0, 0) reproduces the previous depth exactly, so falling
        # back to it keeps the ladder monotone by construction.
        starting_score = exact_cvar(model, qubo, np.array(prefix + [0.0, 0.0]), alpha)
        if -result.fun >= starting_score:
            fixed = prefix + [float(result.x[0]), float(result.x[1])]
            ladder.append(float(-result.fun))
        else:
            fixed = prefix + [0.0, 0.0]
            ladder.append(float(starting_score))

    return LayerwiseResult(
        angles=np.array(fixed),
        cvar=ladder[-1],
        cvar_by_depth=tuple(ladder),
        n_evaluations=total_evaluations,
        success=every_round_converged,
    )


def train_angles_layerwise_aer(
    model: IsingModel,
    qubo,
    p: int,
    alpha: float = DEFAULT_ALPHA,
    seed: int = 1,
    max_evaluations_per_layer: int = 60,
) -> LayerwiseResult:
    """train_angles_layerwise, scored by exact_cvar_aer (a real Qiskit
    Aer circuit, quantum/train.py's own Aer sibling of exact_cvar)
    rather than exact_cvar's numpy route.

    A real structural difference from train_angles_aer's own design,
    not an oversight: that function builds 1 fixed-depth circuit once,
    outside its whole COBYLA loop, because every evaluation trains the
    same p layers. Here the circuit itself grows: round k trains a
    depth-k circuit (k - 1 layers frozen, 2 new angles free), so a
    fresh circuit of the round's own depth is built once per round,
    not once per evaluation and not once for the whole call, the same
    "build once per unit of reuse" principle applied at the grain size
    this trainer's own structure has.

    Checked directly, rather than inherited from
    train_angles_aer's own already-verified single-evaluation
    agreement: matches the monotone-ladder property the numpy trainer
    is built around (round k's own zero-angle floor is never
    undercut, the identical fallback logic, since angles = 0 makes the
    Aer circuit the identity for exactly the same algebraic reason it
    does for the numpy one). The final trained CVaR does not always
    match train_angles_layerwise's own to close tolerance; on 1
    checked instance the 2 routes reached 4.226 and 3.938
    respectively, a real, larger gap than train_angles_aer's own
    worst-case (7.1e-4) against train_angles, consistent with what the
    N = 16 method comparison found separately for the joint trainer:
    COBYLA's own sensitivity to the roughly 1e-15 gap between the
    numpy and Aer routes can, on some instances, compound across a
    training run into a materially different final point, not only a
    nearby one. Stated here as measured, not smoothed into an
    unqualified "comparable quality" claim the way an earlier turn's
    own first draft overclaimed for the joint trainer before being
    corrected.

    Raises
    ------
    ValueError
        If p is less than 1, or max_evaluations_per_layer is less than 1.
    """
    if p < 1:
        raise ValueError(f"p must be at least 1, got {p}")
    if max_evaluations_per_layer < 1:
        raise ValueError(
            f"max_evaluations_per_layer must be at least 1, got {max_evaluations_per_layer}"
        )
    del seed  # deterministic schedule; see train_angles_layerwise's own docstring

    fixed: list[float] = []
    ladder: list[float] = []
    total_evaluations = 0
    every_round_converged = True

    for round_ in range(p):
        depth = round_ + 1
        circuit, params = build_qaoa_circuit(model, depth)
        prefix = list(fixed)
        count = 0

        def negative_cvar(pair, prefix=prefix, circuit=circuit, params=params):
            nonlocal count
            count += 1
            return -exact_cvar_aer(circuit, params, model, qubo, np.array(prefix + list(pair)), alpha)

        result = minimize(
            negative_cvar,
            np.zeros(2),
            method="COBYLA",
            options={"maxiter": max_evaluations_per_layer},
        )
        total_evaluations += count
        every_round_converged = every_round_converged and bool(result.success)

        starting_score = exact_cvar_aer(circuit, params, model, qubo, np.array(prefix + [0.0, 0.0]), alpha)
        if -result.fun >= starting_score:
            fixed = prefix + [float(result.x[0]), float(result.x[1])]
            ladder.append(float(-result.fun))
        else:
            fixed = prefix + [0.0, 0.0]
            ladder.append(float(starting_score))

    return LayerwiseResult(
        angles=np.array(fixed),
        cvar=ladder[-1],
        cvar_by_depth=tuple(ladder),
        n_evaluations=total_evaluations,
        success=every_round_converged,
    )


__all__ = ["LayerwiseResult", "train_angles_layerwise", "train_angles_layerwise_aer"]
