"""The Ising representation every circuit backend and preconditioning
stage builds on.

A QUBO's cost function f(x) over x in {0, 1}^n converts to an Ising
Hamiltonian H(z) over z in {-1, +1}^n by the exact substitution x_i =
(1 - z_i) / 2, so H(z(x)) equals f(x) for every x, not an
approximation; qubo_to_ising performs that conversion once and
IsingModel is the h, J, offset record it produces.

This module held no separate identity before 31 July 2026, when it was
a QAOA implementation detail inside quantum/qaoa.py. By that point 4
circuit backends (qaoa, qaoa-layerwise, dcqo, adapt-qaoa), the
matrix-product-state emulation, the light-cone correlator estimator,
the CVaR trainer, and the preconditioning and patch-improvement stages
all imported IsingModel or qubo_to_ising directly, so the hub role was
already established by usage while the file placement still said the
Ising form was a QAOA-only concern. This module is the correction:
qaoa.py imports IsingModel from here like every other consumer, rather
than owning the definition every sibling module reaches past it for.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class IsingModel:
    """h, J, and offset such that offset + sum h_i z_i + sum_(i,j) J_ij z_i z_j
    equals a QUBO's f(x) exactly under x_i = (1 - z_i) / 2.

    vertices fixes the qubit order; index maps a vertex to its qubit
    position, since a QUBO's own vertices may not be 0..n-1 integers.
    """

    vertices: tuple
    index: dict
    h: np.ndarray
    J: dict  # (position_i, position_j) with position_i < position_j -> coefficient
    offset: float

    @property
    def n(self) -> int:
        return len(self.vertices)


def qubo_to_ising(qubo) -> IsingModel:
    """Convert a QUBO (reformulate.QUBO, maxcut.CutObjective,
    coverage.CoverageObjective, or anything exposing the same
    .vertices /.linear /.quadratic shape) to an IsingModel, by the
    exact substitution in the module docstring.

    qubo.offset, when the object carries one (coverage.CoverageObjective
    does; reformulate.QUBO does too, defaulted to 0.0 by every route
    this package builds so far, so this fix changes nothing for them;
    maxcut.CutObjective carries none at all), is added into the
    computed offset directly: it is a constant shift under the same
    x_i = (1 - z_i) / 2 substitution as every other term, unrelated to
    z, and getattr's 0.0 default makes it a no-op for any QUBO-shaped
    object that does not carry the attribute. Never read before this
    was added (checked directly: no prior QUBO builder in this package
    ever set a nonzero offset, so the gap was real but dormant), and it
    does not change which vertex set any solver chooses regardless,
    since decode reads qubo.evaluate on the candidate directly rather
    than through this model's own offset; it matters for
    quantum.dcqo.problem_energy and any other reader that expects this
    model's energy to equal the QUBO's own evaluate() at the same x,
    which it now does.
    """
    vertices = tuple(sorted(qubo.vertices, key=repr))
    index = {v: i for i, v in enumerate(vertices)}
    n = len(vertices)
    h = np.zeros(n)
    offset = getattr(qubo, "offset", 0.0)
    for v, c in qubo.linear.items():
        h[index[v]] += -c / 2.0
        offset += c / 2.0
    J: dict = {}
    for pair, c in qubo.quadratic.items():
        u, v = tuple(pair)
        iu, iv = index[u], index[v]
        pos = (iu, iv) if iu < iv else (iv, iu)
        h[pos[0]] += -c / 4.0
        h[pos[1]] += -c / 4.0
        J[pos] = J.get(pos, 0.0) + c / 4.0
        offset += c / 4.0
    return IsingModel(vertices=vertices, index=index, h=h, J=J, offset=offset)


__all__ = ["IsingModel", "qubo_to_ising"]
