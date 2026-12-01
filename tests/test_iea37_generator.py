"""Cross-checks for problems/iea37/generate_iea37.py: the candidate counts
the deck prints, the conflict rule as the King's neighbourhood at 130 m
spacing under a 2 D minimum, weights bounded by the rated power and
positive, the wake deficit's own limits, and the committed files
matching a fresh build."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "problems" / "iea37"))
import generate_iea37 as gen  # noqa: E402


def test_wind_rose_sums_to_one_and_turbine_constants():
    assert abs(sum(gen.FREQUENCIES) - 1.0) < 1e-12 and len(gen.FREQUENCIES) == 16
    assert gen.D_ROTOR == 130.0 and gen.V_RATED == 9.8 and gen.P_RATED_KW == 3350.0


def test_candidate_counts_match_the_boundaries():
    assert len(gen.candidates(1300.0)) == 317
    assert len(gen.candidates(2000.0)) == 749
    assert len(gen.candidates(3000.0)) == 1669


def test_deficit_limits_and_power_curve():
    assert gen.deficit(-10.0, 0.0) == 0.0
    assert 0.0 < gen.deficit(260.0, 0.0) < 1.0
    assert gen.deficit(2000.0, 0.0) < gen.deficit(260.0, 0.0)
    assert gen.deficit(260.0, 500.0) < gen.deficit(260.0, 0.0)
    assert gen.power_kw(3.0) == 0.0 and gen.power_kw(9.8) == 3350.0 and gen.power_kw(30.0) == 0.0
    assert abs(gen.power_kw(6.9) - 3350.0 * 0.5**3) < 1e-9


def test_ex16_conflicts_are_the_kings_neighbourhood_and_weights_are_bounded():
    site = gen.build("ex16")
    g = site.graph
    assert g.number_of_nodes() == 317 and g.number_of_edges() == 1168
    xy = site.xy
    for u, v in g.edges:
        assert np.hypot(*(xy[u] - xy[v])) < gen.MIN_SPACING
        assert max(abs(xy[u] - xy[v])) <= gen.GRID + 1e-9
    w = np.array([g.nodes[v]["weight"] for v in g])
    assert w.min() > 0 and w.max() <= gen.P_RATED_KW
    assert gen.reference_occupancy("ex16", 317) == 16 / 317


def test_committed_ex16_files_match_a_fresh_build():
    site = gen.build("ex16")
    weights = [float(x) for x in (ROOT / "problems" / "iea37" / "iea37_ex16_w.weights.txt").read_text().split()]
    assert len(weights) == 317
    assert np.allclose(weights, [site.graph.nodes[v]["weight"] for v in range(317)], atol=1e-5)
    lines = (ROOT / "problems" / "iea37" / "iea37_ex16_w.gph").read_text().splitlines()
    assert lines[1] == "p edge 317 1168"
