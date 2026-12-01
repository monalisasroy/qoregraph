"""Solver-agnostic hardness diagnostics: whether preconditioning eased a
problem, read directly off its coefficient matrix, without timing a
solver at all.

Both are Dupont, Oberoi, and Sundar's own (arXiv:2502.18570, Appendix
B.2), applied here to qoregraph's own pairwise-coefficient dict shape
(quantum.ising.IsingModel.J, or a raw correlator dict of the same
{(i, j): coefficient} shape), letting a caller diagnose either the
original problem's own coupling or the preconditioned one's, whichever
they hand in: the paper's own Fig. 8 plots both on the same axes.

The frustration index (Eq. B1) needs a reference assignment z (the
paper's own z_opt, on the small instances Appendix B considers where
it is known exactly; any candidate solution otherwise) and measures
how strongly that assignment is frustrated with respect to the
coupling: f = 0 means z satisfies every coupled pair's own preference
already (unfrustrated), f = 1 means it satisfies none of them
(maximally frustrated). The normalised gap (Eq. B2) needs only the
coupling itself and measures how well it is approximated by a rank-1
matrix, via a singular-value decomposition: Delta = 1 exactly for a
rank-1 coupling, the paper's own worked example being the infinite-QAOA-depth
limit, where I + Z^(inf) = z_opt z_opt^T is rank-1 by construction.

The paper's own text says the singular values are "sorted in ascending
order," but its own worked example (Delta = 1 for a rank-1 matrix) only
holds when sigma_1 is the largest singular value, checked numerically
here: for a rank-1
matrix, sorting ascending puts the single nonzero value last,
giving Delta = 0, not 1. This module sorts descending (numpy's own
default), matching the worked example exactly, and states the
discrepancy here rather than silently following the text over the
equation.

Neither formula carries a linear (field) term: Appendix B states both
for Max-Cut and Sherrington-Kirkpatrick spin glasses, neither of which
has one. A model with h != 0 (the independent-set family's penalty
QUBO) is accepted by neither function here at all, since h has no
stated role in either formula and inventing one would be exactly the
unverified extension this project's own correctness gate exists to
prevent; only the quadratic coupling is diagnosed.
"""

from __future__ import annotations

import numpy as np


def frustration_index(pairwise: dict, z_reference, n: int) -> float:
    """f = 1/2 + [sum_(i,j) pairwise_ij * z_i * z_j] / [2 * sum_(i,j) |pairwise_ij|],
    Eq. B1, summed here over pairwise's own single-counted keys (i < j);
    the paper's own sum runs over every ordered pair i != j, double-
    counting each coupling, but that doubling cancels between numerator
    and denominator, so the single-counted sum gives the identical f
    (checked in tests/test_diagnostics.py against the doubled form
    directly, not only argued here).

    pairwise is a {(i, j): coefficient} dict, i and j 0-indexed
    positions into z_reference, matching quantum.ising.IsingModel.J's
    own shape; z_reference is indexed by that same position, entries in
    {-1, +1}. n is unused beyond validating z_reference's length,
    kept as an explicit parameter so a caller cannot pass a
    mismatched-length reference silently.

    Returns 0.5 (the formula's own midpoint, neither frustrated nor
    unfrustrated) if pairwise is empty, since the denominator is then
    0 and the ratio is undefined.

    Raises
    ------
    ValueError
        If z_reference does not have length n, or any entry is not
        exactly +1.0 or -1.0.
    """
    if len(z_reference) != n:
        raise ValueError(f"z_reference must have length n={n}, got {len(z_reference)}")
    for z in z_reference:
        if z not in (1.0, -1.0, 1, -1):
            raise ValueError(f"z_reference entries must be +-1, got {z!r}")

    if not pairwise:
        return 0.5

    numerator = 0.0
    denominator = 0.0
    for (i, j), c in pairwise.items():
        numerator += c * z_reference[i] * z_reference[j]
        denominator += abs(c)

    return 0.5 + numerator / (2.0 * denominator)


def normalised_gap(pairwise: dict, n: int) -> float:
    """Delta = (sigma_2 - sigma_1) / (sigma_N - sigma_1), Eq. B2, the
    singular values of I + M (M the dense symmetric matrix pairwise
    represents) sorted descending (module docstring states why,
    against the paper's own "ascending" text). Delta in [0, 1]
    (module docstring); Delta = 1 for a coupling I + M exactly rank-1.

    pairwise is a {(i, j): coefficient} dict, i and j 0-indexed
    positions in 0..n-1, matching quantum.ising.IsingModel.J's own
    shape (i < j, single-counted; a missing pair is read as
    coefficient 0, no self-coupling term is read from pairwise even if
    present).

    Raises
    ------
    ValueError
        If n < 3: sigma_2 and sigma_N are the same index at n = 2,
        making the gap either undefined or trivially 0, and n = 1 has
        no sigma_2 at all.
    """
    if n < 3:
        raise ValueError(f"normalised_gap needs n >= 3 to have distinct sigma_1, sigma_2, sigma_N; got n={n}")

    matrix = np.eye(n)
    for (i, j), c in pairwise.items():
        if i == j:
            continue  # no self-coupling term is read from pairwise
        matrix[i, j] += c
        matrix[j, i] += c

    singular_values = np.linalg.svd(matrix, compute_uv=False)  # descending by default
    sigma_1, sigma_2, sigma_n = singular_values[0], singular_values[1], singular_values[-1]
    if sigma_n == sigma_1:
        raise ValueError("normalised_gap is undefined when every singular value is equal (a degenerate coupling)")
    return (sigma_2 - sigma_1) / (sigma_n - sigma_1)


__all__ = ["frustration_index", "normalised_gap"]
