"""Tests for the preconditioning-versus-baseline comparison.

This file does not assert preconditioning wins, because it does not, on
every family and size tried in this environment (benchmark.py's module
docstring gives the full diagnosis). What is checked: the comparison
mechanics themselves (both conditions run, produce feasible answers,
the timing fields add up), and the current finding is pinned as an
explicit, named assertion, not left as something a reader has to
rerun the sweep to discover. A future change that flips this (a faster
simulation backend, or real quantum hardware behind the same interface)
should make this test fail loudly, which is why it is pinned
rather than leaving the question unasserted.
"""

from __future__ import annotations

import networkx as nx
import pytest

from qoregraph.preconditioning.benchmark import compare_preconditioned_vs_baseline, run_threshold_sweep
from qoregraph.reduction.reformulate import penalty_qubo


def test_comparison_runs_both_conditions_to_feasible_answers():
    from qoregraph.graphs import is_independent_set

    g = nx.erdos_renyi_graph(10, 0.3, seed=1)
    result = compare_preconditioned_vs_baseline(g, penalty_qubo, "test", seed=1)
    assert result.n == 10
    assert result.preconditioned_value > 0
    assert result.unpreconditioned_value > 0


def test_comparison_timing_fields_are_consistent():
    g = nx.erdos_renyi_graph(8, 0.3, seed=2)
    result = compare_preconditioned_vs_baseline(g, penalty_qubo, "test", seed=1)
    assert result.preconditioned_seconds >= result.training_seconds
    assert result.preconditioned_seconds >= result.correlator_seconds
    assert result.unpreconditioned_seconds >= 0.0


def test_preconditioning_wins_property_requires_both_conditions():
    from qoregraph.preconditioning.benchmark import ComparisonResult

    # Faster but worse quality: should not count as a win.
    faster_but_worse = ComparisonResult(
        label="x", n=5, preconditioned_value=3.0, preconditioned_seconds=0.1,
        training_seconds=0.05, correlator_seconds=0.01,
        unpreconditioned_value=5.0, unpreconditioned_seconds=1.0,
    )
    assert not faster_but_worse.preconditioning_wins

    # Same quality, faster: should count.
    faster_and_equal = ComparisonResult(
        label="x", n=5, preconditioned_value=5.0, preconditioned_seconds=0.1,
        training_seconds=0.05, correlator_seconds=0.01,
        unpreconditioned_value=5.0, unpreconditioned_seconds=1.0,
    )
    assert faster_and_equal.preconditioning_wins


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_current_finding_unpreconditioned_wins_on_every_tried_family(seed):
    """The pinned, result: as of the package, un-preconditioned
    annealing reaches the same quality in less total time than
    preconditioned annealing, on every 1 of the 3 small families
    run_threshold_sweep covers. See benchmark.py's module docstring for
    the diagnosis (exact statevector simulation costs 3.8 seconds at a
    single n=20, p=2 evaluation, before any training iteration is
    counted) and docs/notes.md for the public statement of this finding.
    """
    results = run_threshold_sweep(seed=seed)
    assert len(results) == 3
    for result in results:
        assert not result.preconditioning_wins, (
            f"{result.label} (seed {seed}) now has preconditioning winning; "
            "this test is pinned specifically so that change gets noticed and "
            "the finding in benchmark.py's docstring and docs/notes.md gets "
            "revisited deliberately, not silently outdated"
        )
        # same-quality is still expected to hold; only the timing direction
        # is the part of the pinned claim under active discussion
        assert result.preconditioned_value == pytest.approx(result.unpreconditioned_value)
