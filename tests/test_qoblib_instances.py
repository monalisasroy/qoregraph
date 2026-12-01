"""Validation against real QOBLIB instances.

The threshold:
match ReduMIS quality on the QOBLIB 64-node instance (known MIS 10) and
es60fst02, with feasible outputs. Every value in this file is the
recorded best-known independent-set size from
problems/qoblib/PROVENANCE.md, itself read from QOBLIB's own
solutions/README.md at the ZIB-AOPT/QOBLIB mirror, not a number this
package computed and is now checking against itself.
"""

from __future__ import annotations

import pathlib

import pytest

from qoregraph.graphs import is_independent_set, is_maximal_independent_set
from qoregraph.problems.loaders import load_dimacs_graph
from qoregraph.pipeline import solve

QOBLIB_DIR = pathlib.Path(__file__).resolve().parents[1] / "problems" / "qoblib"

# instance filename -> recorded best-known independent-set size
RECORDED_BEST_KNOWN = {
    "sloane_1dc_64.gph": 10,
    "es60fst02.gph": 88,
    "aves-sparrow-social.gph": 13,
    "karate.gph": 20,
    "chesapeake.gph": 17,
    "C125-9.gph": 34,
    # Added to compare directly against Angara et al. (arXiv:2604.25162)
    # Table I and Table II; every value below is QOBLIB's own recorded
    # solution (07-independentset/solutions/*.opt.sol at the ZIB-AOPT/QOBLIB
    # mirror), independently cross-checked against the paper's own "Opt"
    # column before being committed here, not transcribed from the paper.
    "es60fst01.gph": 60,
    "es60fst03.gph": 55,
    "es60fst04.gph": 78,
    "farm.gph": 10,
    "football.gph": 16,
    "insecta-ant-colony1-day38.gph": 6,
    "mammalia-kangaroo-interactions.gph": 4,
    "sloane_1dc_128.gph": 16,
    "sloane_1zc_128.gph": 18,
}


@pytest.mark.parametrize("filename,expected", sorted(RECORDED_BEST_KNOWN.items()))
def test_highs_matches_recorded_best_known(filename, expected):
    graph = load_dimacs_graph(QOBLIB_DIR / filename)
    result = solve(graph, problem="maxis", solver="highs")
    assert is_independent_set(graph, result.solution)
    assert is_maximal_independent_set(graph, result.solution)
    assert result.value == pytest.approx(expected), (
        f"{filename}: got {result.value}, QOBLIB records {expected}"
    )


def test_threshold_to_advance_pair_explicitly():
    """The 2 threshold instances, checked together as a single
    pass/fail."""
    sixty_four = load_dimacs_graph(QOBLIB_DIR / "sloane_1dc_64.gph")
    es60fst02 = load_dimacs_graph(QOBLIB_DIR / "es60fst02.gph")
    result_64 = solve(sixty_four, problem="maxis", solver="highs")
    result_es = solve(es60fst02, problem="maxis", solver="highs")
    assert result_64.value == pytest.approx(10.0)
    assert result_es.value == pytest.approx(88.0)
    assert is_independent_set(sixty_four, result_64.solution)
    assert is_independent_set(es60fst02, result_es.solution)


def test_karate_is_now_fully_resolved_by_kernelisation_alone():
    """Pinned because it is a real (not synthetic) number: this
    social network now reduces completely, kernel size 0, since
    the domination rule (adopted from reducerepair, re-derived and
    re-verified) is strictly more than the
    isolated-and-pendant rules it replaced, which left a residual kernel
    fraction of 9% here."""
    from qoregraph.reduction.reduce import reduce_independent_set

    graph = load_dimacs_graph(QOBLIB_DIR / "karate.gph")
    result = reduce_independent_set(graph)
    assert result.n_after_reduction == 0
    assert result.fraction_removed == 1.0


def test_greedy_is_feasible_on_every_real_instance():
    """Greedy is not expected to match the optimum; it is expected to be
    feasible and maximal on every real instance, the floor every other
    solver and, later, every quantum-stage sample is measured against."""
    for filename in RECORDED_BEST_KNOWN:
        graph = load_dimacs_graph(QOBLIB_DIR / filename)
        result = solve(graph, problem="maxis", solver="greedy")
        assert is_independent_set(graph, result.solution)
        assert is_maximal_independent_set(graph, result.solution)
        assert result.value <= RECORDED_BEST_KNOWN[filename] + 1e-9
