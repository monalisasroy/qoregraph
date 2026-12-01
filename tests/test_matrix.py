"""Tests for qoregraph.matrix: the ablation grid, its seed policy, its
log schema, and its figures.

The seed policy is the load-bearing part: a stochastic backend gets 1
row per seed and a deterministic backend exactly 1 row however many
seeds are asked for, and the aggregate marks the difference. A change
that starts sweeping greedy, or stops sweeping the annealers,
fails here.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from qoregraph.problems.instances import load_problem
from qoregraph.matrix import MATRIX_LOG_COLUMNS, MatrixCell, format_cells, run_matrix, seeds_for
from qoregraph.reporting.figures import plot_matrix_stage_time, plot_matrix_value

REPO_ROOT = Path(__file__).resolve().parents[1]


def _instance(name: str):
    return load_problem(REPO_ROOT / "problems" / f"{name}.toml")


def test_seeds_for_deterministic_is_one_and_stochastic_is_all():
    seeds = [1, 2, 3, 4]
    assert seeds_for("greedy", seeds) == [1]
    assert seeds_for("highs", seeds) == [1]
    assert seeds_for("openjij-sa", seeds) == seeds
    assert seeds_for("dwave-tabu", seeds) == seeds


def test_run_matrix_row_counts_and_schema(tmp_path):
    instance = _instance("small_kernel_maxis")
    seeds = [1, 2, 3]
    log_path, cells, rows, skipped = run_matrix([instance], ["greedy", "openjij-sa"], seeds, tmp_path)
    assert skipped == []
    lines = log_path.read_text().splitlines()
    assert lines[0].split("\t") == list(MATRIX_LOG_COLUMNS)
    # 2 arms each: greedy 1 run per arm, openjij-sa 3 runs per arm.
    assert len(lines) == 1 + 2 * 1 + 2 * 3
    assert len(cells) == 4
    greedy_cells = [c for c in cells if c.solver == "greedy"]
    stochastic_cells = [c for c in cells if c.solver == "openjij-sa"]
    assert all(c.runs == 1 for c in greedy_cells)
    assert all(c.runs == 3 for c in stochastic_cells)
    # Both arms present for an independent-set instance.
    assert {c.was_reduced for c in cells} == {True, False}
    # The no-reduction arm reports the full graph as its kernel.
    for cell in cells:
        if not cell.was_reduced:
            assert cell.n_after_reduction == cell.n_before_reduction
            assert cell.fraction_removed == 0.0


def test_run_matrix_maxcut_sweeps_both_plans(tmp_path):
    """Max-Cut now has 2 registered plans (maxcut, maxcut-reduce), so
    the matrix sweeps both arms, the same as the independent-set
    family's reduce-versus-not sweep."""
    instance = _instance("er_maxcut")
    _, cells, _, skipped = run_matrix([instance], ["local-search"], [1, 2], tmp_path)
    assert skipped == []
    assert {c.was_reduced for c in cells} == {False, True}
    assert {c.pipeline for c in cells} == {"maxcut", "maxcut-reduce"}


def test_run_matrix_maxcover_sweeps_its_one_plan(tmp_path):
    """maxcover carries no reduce stage (problems/classes.py's own
    why_no_reduction states why) and registers exactly 1 plan
    ("coverage"), so this is a single-arm check, unlike the
    independent-set and Max-Cut cases above; stated as such here
    rather than padded to look like their 2-arm pattern."""
    instance = load_problem(REPO_ROOT / "problems" / "gridcover" / "gridnet_n12_mu2_s1.toml")
    log_path, cells, rows, skipped = run_matrix([instance], ["highs", "dwave-tabu"], [1, 2], tmp_path)
    assert skipped == []
    assert {c.was_reduced for c in cells} == {False}
    assert {c.pipeline for c in cells} == {"coverage"}
    highs_cells = [c for c in cells if c.solver == "highs"]
    tabu_cells = [c for c in cells if c.solver == "dwave-tabu"]
    assert all(c.runs == 1 for c in highs_cells)
    assert all(c.runs == 2 for c in tabu_cells)
    # This instance's certified optimum (problems/gridcover/PROVENANCE.md)
    # is 11.0; highs is exact, so it must reach it exactly.
    assert highs_cells[0].value_median == pytest.approx(11.0)


def test_run_matrix_rejects_empty_arguments(tmp_path):
    instance = _instance("small_kernel_maxis")
    with pytest.raises(ValueError):
        run_matrix([], ["greedy"], [1], tmp_path)
    with pytest.raises(ValueError):
        run_matrix([instance], [], [1], tmp_path)
    with pytest.raises(ValueError):
        run_matrix([instance], ["greedy"], [], tmp_path)


def test_run_matrix_tags_are_unique_per_row(tmp_path):
    instance = _instance("small_kernel_maxis")
    log_path, _, _, _ = run_matrix([instance], ["greedy", "openjij-sa"], [1, 2], tmp_path)
    lines = log_path.read_text().splitlines()[1:]
    tags = [line.split("\t")[0] for line in lines]
    assert len(tags) == len(set(tags))


def test_run_matrix_timing_columns_are_consistent(tmp_path):
    instance = _instance("small_kernel_maxis")
    log_path, _, _, _ = run_matrix([instance], ["greedy"], [1], tmp_path)
    header, *rows = log_path.read_text().splitlines()
    columns = header.split("\t")
    for row in rows:
        values = dict(zip(columns, row.split("\t")))
        t_reduce = float(values["t_reduce_s"])
        t_solve = float(values["t_solve_s"])
        t_repair = float(values["t_repair_s"])
        t_total = float(values["t_total_s"])
        assert t_reduce >= 0.0 and t_solve >= 0.0 and t_repair >= 0.0
        assert abs(t_total - (t_reduce + t_solve + t_repair)) < 1e-9
        if values["was_reduced"] == "False":
            assert t_reduce == 0.0


def test_format_cells_marks_deterministic_backends(tmp_path):
    instance = _instance("small_kernel_maxis")
    _, cells, _, _ = run_matrix([instance], ["greedy", "openjij-sa"], [1, 2], tmp_path)
    table = format_cells(cells)
    assert "1*" in table
    assert "deterministic backend" in table


def test_matrix_figures_are_written(tmp_path):
    instance = _instance("small_kernel_maxis")
    _, cells, rows, _ = run_matrix([instance], ["greedy", "openjij-sa"], [1, 2], tmp_path)
    value_path = plot_matrix_value(cells, instance.name, tmp_path / "value.png")
    time_path = plot_matrix_stage_time(rows[instance.name], instance.name, tmp_path / "time.png")
    assert value_path.exists() and value_path.stat().st_size > 0
    assert time_path.exists() and time_path.stat().st_size > 0


def test_plot_matrix_value_rejects_an_unknown_instance(tmp_path):
    instance = _instance("small_kernel_maxis")
    _, cells, _, _ = run_matrix([instance], ["greedy"], [1], tmp_path)
    with pytest.raises(ValueError):
        plot_matrix_value(cells, "no-such-instance", tmp_path / "x.png")


# --- the 2 markers the printed table carries beyond the numbers ---------------


def _cell(instance, solver, reduced, median, iqr, n_after_reduction):
    return MatrixCell(
        instance=instance,
        problem="maxis",
        solver=solver,
        was_reduced=reduced,
        runs=5,
        value_median=median,
        value_iqr=iqr,
        t_total_median_s=0.01,
        fraction_removed=0.0 if n_after_reduction else 1.0,
        n_after_reduction=n_after_reduction,
        n_before_reduction=41,
    )


def test_table_marks_an_arm_difference_the_spread_does_not_resolve():
    """Medians 13 and 15 with an interquartile range of 2 is a difference
    smaller than the noise it is read against, which is the reading that
    inverted between 3 and 15 seeds on a real instance."""
    cells = [
        _cell("inst", "openjij-sa", True, 13.0, 2.0, 39),
        _cell("inst", "openjij-sa", False, 15.0, 2.0, 41),
    ]
    text = format_cells(cells)
    assert "not resolved at this seed count" in text
    assert "inst openjij-sa" in text


def test_table_leaves_a_resolved_arm_difference_unmarked():
    cells = [
        _cell("inst", "openjij-sa", True, 15.0, 0.0, 39),
        _cell("inst", "openjij-sa", False, 12.0, 0.0, 41),
    ]
    assert "not resolved at this seed count" not in format_cells(cells)


def test_table_does_not_mark_a_deterministic_backend():
    """A deterministic backend has no spread, so its arm difference is
    exact and the overlap rule does not apply to it."""
    cells = [
        _cell("inst", "greedy", True, 13.0, 0.0, 39),
        _cell("inst", "greedy", False, 15.0, 0.0, 41),
    ]
    assert "not resolved at this seed count" not in format_cells(cells)


def test_table_names_an_instance_the_reduction_solved_outright():
    """With an empty kernel no solver ran, so every backend's value on
    the reduce arm is the reduction's own answer, and a reader scanning
    the value column should not read it as a solver result."""
    cells = [
        _cell("solved", "qaoa", True, 109.0, 0.0, 0),
        _cell("solved", "qaoa", False, 102.0, 1.0, 41),
    ]
    text = format_cells(cells)
    assert "n_after_reduction = 0" in text
    assert "solved" in text.split("n_after_reduction = 0")[1]
