"""Tests for qoregraph.preconditioning.diagnostics: the frustration index
and normalised gap, checked against the paper's own worked examples
before anything downstream uses it.
"""

from __future__ import annotations

import numpy as np
import pytest

from qoregraph.preconditioning.diagnostics import frustration_index, normalised_gap


# --- normalised_gap ----------------------------------------------------------


def test_rank_1_coupling_gives_gap_exactly_1():
    """I + M rank-1 (Dupont, Oberoi, and Sundar's own infinite-depth
    worked example, I + Z^(inf) = z_opt z_opt^T) must give Delta = 1
    exactly, the check that ruled out the paper's own "ascending" text
    in favour of sorting descending (module docstring)."""
    n = 8
    z_opt = np.array([1, -1, 1, 1, -1, -1, 1, -1], dtype=float)
    pairwise = {(i, j): -z_opt[i] * z_opt[j] for i in range(n) for j in range(i + 1, n)}
    assert normalised_gap(pairwise, n) == pytest.approx(1.0)


@pytest.mark.parametrize("seed", range(10))
def test_gap_stays_within_0_and_1_on_random_coupling(seed):
    rng = np.random.default_rng(seed)
    n = 7
    pairwise = {(i, j): float(rng.uniform(-2, 2)) for i in range(n) for j in range(i + 1, n) if rng.random() < 0.6}
    if not pairwise:
        pytest.skip("empty coupling this draw")
    gap = normalised_gap(pairwise, n)
    assert -1e-9 <= gap <= 1.0 + 1e-9


def test_gap_raises_below_n_3():
    with pytest.raises(ValueError):
        normalised_gap({(0, 1): 1.0}, 2)


def test_gap_raises_on_degenerate_coupling():
    with pytest.raises(ValueError):
        normalised_gap({}, 4)  # I alone: every singular value 1, sigma_N == sigma_1


# --- frustration_index -------------------------------------------------------


def test_fully_unfrustrated_reference_gives_f_0():
    """z chosen to minimise every coupled term (opposite sign to the
    coefficient on every pair) must give f = 0 exactly."""
    pairwise = {(0, 1): 2.0}
    assert frustration_index(pairwise, [1.0, -1.0], 2) == pytest.approx(0.0)


def test_fully_frustrated_reference_gives_f_1():
    pairwise = {(0, 1): 2.0}
    assert frustration_index(pairwise, [1.0, 1.0], 2) == pytest.approx(1.0)


def test_empty_pairwise_gives_the_formulas_own_midpoint():
    assert frustration_index({}, [1.0, -1.0], 2) == pytest.approx(0.5)


@pytest.mark.parametrize("seed", range(15))
def test_single_counted_sum_matches_the_papers_own_doubled_sum(seed):
    """Eq. B1 sums over every ordered pair i != j; this module sums
    single-counted (i < j) pairs only, on the claim that the factor of
    2 cancels between numerator and denominator. Checked directly
    against the doubled form here, not only argued in the docstring."""
    rng = np.random.default_rng(seed)
    n = 6
    pairwise = {(i, j): float(rng.uniform(-2, 2)) for i in range(n) for j in range(i + 1, n)}
    z = [float(s) for s in rng.choice([-1.0, 1.0], size=n)]

    f_single = frustration_index(pairwise, z, n)

    numerator_doubled = 2.0 * sum(c * z[i] * z[j] for (i, j), c in pairwise.items())
    denominator_doubled = 2.0 * sum(abs(c) for c in pairwise.values())
    f_doubled = 0.5 + numerator_doubled / (2.0 * denominator_doubled)

    assert f_single == pytest.approx(f_doubled)


def test_frustration_stays_within_0_and_1_on_random_instances():
    rng = np.random.default_rng(3)
    n = 6
    pairwise = {(i, j): float(rng.uniform(-2, 2)) for i in range(n) for j in range(i + 1, n)}
    for _ in range(20):
        z = [float(s) for s in rng.choice([-1.0, 1.0], size=n)]
        f = frustration_index(pairwise, z, n)
        assert -1e-9 <= f <= 1.0 + 1e-9


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        frustration_index({(0, 1): 1.0}, [1.0], 2)


def test_non_pm1_entry_raises():
    with pytest.raises(ValueError):
        frustration_index({(0, 1): 1.0}, [1.0, 0.5], 2)


# --- integration: preconditioning should trend the diagnostics the paper claims ---


def test_preconditioning_trends_frustration_down_and_gap_up_on_maxcut():
    """Not a universal claim (Fig. 8 shows the trend is not monotone at
    shallow p for random 3-regular graphs, stated plainly in
    docs/algorithm.md once the maxcut-reduce section is updated); this
    checks the trend holds at the infinite-depth limit specifically,
    where the paper's own claim is exact rather than empirical."""
    n = 8
    z_opt = np.array([1, -1, 1, 1, -1, 1, -1, -1], dtype=float)
    rng = np.random.default_rng(5)
    original = {(i, j): float(rng.uniform(0.5, 2.0)) for i in range(n) for j in range(i + 1, n) if rng.random() < 0.5}
    if not original:
        pytest.skip("empty coupling this draw")
    preconditioned_inf = {(i, j): -z_opt[i] * z_opt[j] for i in range(n) for j in range(i + 1, n)}

    f_original = frustration_index(original, list(z_opt), n)
    f_preconditioned = frustration_index(preconditioned_inf, list(z_opt), n)
    gap_original = normalised_gap(original, n)
    gap_preconditioned = normalised_gap(preconditioned_inf, n)

    assert f_preconditioned == pytest.approx(0.0)  # z_opt is exactly unfrustrated w.r.t. its own infinite-depth model
    assert gap_preconditioned == pytest.approx(1.0)  # exactly rank-1 at infinite depth
    assert f_preconditioned <= f_original + 1e-9
    assert gap_preconditioned >= gap_original - 1e-9
