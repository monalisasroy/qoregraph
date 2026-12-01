"""Approximation-ratio and fidelity calculations, one implementation.

Before this module existed, "ratio to the certified optimum" was computed
inline, separately, in each study script. The formula is simple enough
that this rarely drifted, but "simple enough to not need a shared
function" is exactly the reasoning that produced two disagreeing colour
dictionaries elsewhere in this repository; the same discipline applies
here before it causes the same problem.
"""

from __future__ import annotations


def approximation_ratio(achieved: float, certified_optimum: float) -> float:
    """achieved / certified_optimum. Raises rather than silently returning
    nan or inf if certified_optimum is not strictly positive, since a
    zero or negative reference optimum means the instance itself needs
    checking, not a quietly wrong ratio."""
    if certified_optimum <= 0:
        raise ValueError(f"certified_optimum must be > 0, got {certified_optimum}")
    return achieved / certified_optimum


def best_of(ratios: list[float]) -> float:
    """The best (maximum) ratio achieved across a sweep, e.g. across
    every subgraph size k tested for one backend on one instance. This is
    the "best achievable by the hybrid pipeline" figure used in the
    hybrid-vs-classical-on-the-full-graph comparison: the hybrid pipeline
    is free to choose its own decomposition size, so its fair comparator
    against classical-on-the-full-graph is its best cell, not its mean or
    its worst."""
    if not ratios:
        raise ValueError("ratios is empty")
    return max(ratios)


def state_fidelity(probability_on_target_manifold: float) -> float:
    """The probability mass a sampled or exact state places on the
    target (optimal, or degenerate-optimal-manifold) computational basis
    states, already a fidelity-like quantity in [0, 1] for a classical
    read-out distribution. Named separately from approximation_ratio
    because the two are not interchangeable: a state can place high
    probability on the optimal manifold (high fidelity) while a
    best-of-k decode still reports a lower ratio if k is small, and a
    single lucky shot can give ratio 1.0 with very low fidelity. Both
    numbers belong in a report; neither substitutes for the other.
    """
    if not (0.0 <= probability_on_target_manifold <= 1.0 + 1e-9):
        raise ValueError(f"probability must be in [0, 1], got {probability_on_target_manifold}")
    return min(1.0, max(0.0, probability_on_target_manifold))


__all__ = ["approximation_ratio", "best_of", "state_fidelity"]
