"""Generic random QUBO/Ising instances: not an independent-set problem at
all, and deliberately so. Every other family in this repository (CATS,
Mosetti, Erdos-Renyi) is an MWIS problem wearing a different graph. This
generator instead draws a random symmetric coupling matrix J and field h
directly, the way a hardware benchmark or a spin-glass study would, so
a solver can be stress-tested on Ising instances with no independent-set
semantics, no feasibility constraint, and no "certified optimum via
HiGHS on a conflict graph" shortcut available. The certified reference
here is brute force (n <= 20) or simulated annealing's best-of-many
(n > 20, reported as a bound, not a certified optimum, and labelled as
such).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RandomIsingInstance:
    h: np.ndarray            # length n, linear fields
    J: dict                  # {(i, j): coupling}, i < j, sparse
    n: int
    density: float
    seed: int


def random_ising_instance(n: int, density: float = 0.3, seed: int = 1,
                            field_scale: float = 1.0, coupling_scale: float = 1.0) -> RandomIsingInstance:
    rng = np.random.default_rng(seed)
    h = rng.uniform(-field_scale, field_scale, size=n)
    J = {}
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < density:
                J[(i, j)] = float(rng.uniform(-coupling_scale, coupling_scale))
    return RandomIsingInstance(h=h, J=J, n=n, density=density, seed=seed)


def ising_energy(instance: RandomIsingInstance, spins: np.ndarray) -> float:
    """spins is a length-n array of +/-1. Standard Ising energy convention,
    E = sum_i h_i s_i + sum_{i<j} J_ij s_i s_j."""
    energy = float(np.dot(instance.h, spins))
    for (i, j), coupling in instance.J.items():
        energy += coupling * spins[i] * spins[j]
    return energy


def brute_force_ground_state(instance: RandomIsingInstance) -> tuple[float, np.ndarray]:
    if instance.n > 20:
        raise ValueError("brute force needs n <= 20")
    best_energy, best_spins = np.inf, None
    for mask in range(1 << instance.n):
        spins = np.array([1 if (mask >> i) & 1 else -1 for i in range(instance.n)])
        e = ising_energy(instance, spins)
        if e < best_energy:
            best_energy, best_spins = e, spins
    return best_energy, best_spins


__all__ = ["RandomIsingInstance", "random_ising_instance", "ising_energy", "brute_force_ground_state"]
