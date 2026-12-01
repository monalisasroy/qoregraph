"""Tests for the figures module: a real PNG is written and is non-trivial
in size; the exact pixels are not asserted, since that is a visual
concern a human checks, not a numeric one this suite certifies.
"""

from __future__ import annotations

from qoregraph.pipeline import RunResult
from qoregraph.reporting.figures import plot_kernel_size, plot_fraction_removed


def _fake_results():
    return [
        ("alpha", RunResult("maxis", frozenset(), 5.0, "maximise", 0.6, 4, 10)),
        ("beta", RunResult("maxis", frozenset(), 8.0, "maximise", 0.2, 8, 10)),
        ("gamma", RunResult("maxis", frozenset(), 3.0, "maximise", 1.0, 0, 12)),
    ]


def test_plot_fraction_removed_writes_a_real_file(tmp_path):
    path = plot_fraction_removed(_fake_results(), tmp_path / "reduction.png")
    assert path.exists()
    assert path.stat().st_size > 1000  # a real rendered PNG, not an empty stub


def test_plot_kernel_size_writes_a_real_file(tmp_path):
    path = plot_kernel_size(_fake_results(), tmp_path / "kernel.png")
    assert path.exists()
    assert path.stat().st_size > 1000


def test_plot_handles_a_single_instance(tmp_path):
    single = [("only", RunResult("maxcut", frozenset(), 4.0, "maximise", 0.0, 6, 6))]
    path = plot_fraction_removed(single, tmp_path / "single.png")
    assert path.exists()


def test_plot_creates_missing_output_directory(tmp_path):
    nested = tmp_path / "figures" / "nested"
    path = plot_fraction_removed(_fake_results(), nested / "out.png")
    assert path.exists()
    assert path.parent == nested
