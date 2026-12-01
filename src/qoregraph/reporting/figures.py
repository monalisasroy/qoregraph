"""Figures: the reduction fraction, the kernel size, and the 2 ablation
views of the matrix, drawn only from values the production path already
computes and the tests already check.

Every figure takes a sequence of (label, RunResult) pairs or a list of
aggregated MatrixCell rows, and writes a single PNG whose filename
names what is plotted. Matplotlib runs the Agg backend, so a figure
renders on a machine with no display, which is what a
continuous-integration runner is. Every colour comes from
qoregraph.reporting.palette by its purpose-assigned name; no call site writes a
colour string of its own.
"""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qoregraph.reporting.palette import (
    COLOUR_BACKGROUND,
    COLOUR_KERNEL,
    COLOUR_REDUCTION,
    COLOUR_REPAIR,
    COLOUR_SOLVE,
    COLOUR_TEXT,
    COLOUR_UNREDUCED,
)
from qoregraph.pipeline import RunResult


def _dark_axes(ax):
    ax.set_facecolor(COLOUR_BACKGROUND)
    ax.figure.set_facecolor(COLOUR_BACKGROUND)
    ax.tick_params(colors=COLOUR_TEXT)
    ax.xaxis.label.set_color(COLOUR_TEXT)
    ax.yaxis.label.set_color(COLOUR_TEXT)
    ax.title.set_color(COLOUR_TEXT)
    for spine in ax.spines.values():
        spine.set_color(COLOUR_TEXT)
    return ax


def _save(fig, output_path) -> pathlib.Path:
    output_path = pathlib.Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, facecolor=COLOUR_BACKGROUND)
    plt.close(fig)
    return output_path


def plot_fraction_removed(results, output_path) -> pathlib.Path:
    """Bar chart of reduction fraction per instance, 1 minus kernel over original.

    Parameters
    ----------
    results : sequence of (str, RunResult)
        Label and result pairs, in the order to display them.
    output_path : str or pathlib.Path
        Where to write the PNG.
    """
    labels = [label for label, _ in results]
    fractions = [result.fraction_removed for _, result in results]
    fig, ax = plt.subplots(figsize=(max(6, 0.6 * len(labels)), 4))
    _dark_axes(ax)
    ax.bar(labels, fractions, color=COLOUR_REDUCTION)
    ax.set_ylabel("fraction removed by reduction")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Reduction: fraction of each instance removed before any solver runs")
    plt.xticks(rotation=45, ha="right", color=COLOUR_TEXT)
    fig.tight_layout()
    return _save(fig, output_path)


def plot_kernel_size(results, output_path) -> pathlib.Path:
    """Original size against kernel size per instance, the residual-core view."""
    labels = [label for label, _ in results]
    original = [result.n_before_reduction for _, result in results]
    kernel = [result.n_after_reduction for _, result in results]
    x = range(len(labels))
    fig, ax = plt.subplots(figsize=(max(6, 0.6 * len(labels)), 4))
    _dark_axes(ax)
    ax.bar(x, original, color=COLOUR_REDUCTION, label="original", alpha=0.5)
    ax.bar(x, kernel, color=COLOUR_KERNEL, label="kernel")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=45, ha="right", color=COLOUR_TEXT)
    ax.set_ylabel("vertex count")
    ax.set_title("Size before and after reduction")
    ax.legend(facecolor=COLOUR_BACKGROUND, labelcolor=COLOUR_TEXT)
    fig.tight_layout()
    return _save(fig, output_path)


def plot_matrix_value(cells, instance_name: str, output_path) -> pathlib.Path:
    """Median value per solver for one instance, the 2 reduction arms
    side by side, interquartile range as the error bar.

    cells is the aggregated MatrixCell list from matrix.run_matrix,
    filtered here to instance_name. The with-reduction arm carries the
    reduce stage's own colour; the no-reduction arm is the neutral
    baseline colour, per qoregraph.reporting.palette. A Max-Cut instance has 1 arm
    and the figure states so in its title.
    """
    rows = [c for c in cells if c.instance == instance_name]
    if not rows:
        raise ValueError(f"no matrix cells for instance {instance_name!r}")
    solvers = sorted({c.solver for c in rows}, key=lambda s: [c.solver for c in rows].index(s))
    reduce_rows = {c.solver: c for c in rows if c.was_reduced}
    plain_rows = {c.solver: c for c in rows if not c.was_reduced}
    x = range(len(solvers))
    width = 0.38
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(solvers)), 4))
    _dark_axes(ax)
    if reduce_rows:
        ax.bar(
            [i - width / 2 if plain_rows else i for i in x],
            [reduce_rows[s].value_median if s in reduce_rows else 0.0 for s in solvers],
            width,
            yerr=[reduce_rows[s].value_iqr if s in reduce_rows else 0.0 for s in solvers],
            color=COLOUR_REDUCTION,
            ecolor=COLOUR_TEXT,
            capsize=3,
            label="with reduction",
        )
    if plain_rows:
        ax.bar(
            [i + width / 2 for i in x],
            [plain_rows[s].value_median if s in plain_rows else 0.0 for s in solvers],
            width,
            yerr=[plain_rows[s].value_iqr if s in plain_rows else 0.0 for s in solvers],
            color=COLOUR_UNREDUCED,
            ecolor=COLOUR_TEXT,
            capsize=3,
            label="no reduction",
        )
    ax.set_xticks(list(x))
    ax.set_xticklabels(solvers, rotation=30, ha="right", color=COLOUR_TEXT)
    ax.set_ylabel("median value (error bar: interquartile range)")
    problem = rows[0].problem
    arm_note = "" if plain_rows else " (Max-Cut: no reduce stage, single arm)"
    ax.set_title(f"{instance_name} ({problem}): value by solver and reduction arm{arm_note}")
    ax.legend(facecolor=COLOUR_BACKGROUND, labelcolor=COLOUR_TEXT)
    fig.tight_layout()
    return _save(fig, output_path)


def plot_matrix_stage_time(results, instance_name: str, output_path) -> pathlib.Path:
    """Stacked per-stage time per solver for one instance's
    with-reduction runs: reduce, solve, and repair each in their own
    stage colour, so where the wall-clock goes is read off the bar.

    results is the (label, RunResult) list matrix.run_matrix returns
    for this instance; only the "solver/reduce" arm rows are drawn,
    because the no-reduction arm has no reduce segment by construction
    and mixing the arms in one stacked chart hides that.
    """
    rows = [(label, r) for label, r in results if label.endswith("/reduce")]
    if not rows:
        rows = [(label, r) for label, r in results]
    labels = [label.split("/")[0] for label, _ in rows]
    reduce_t = [r.t_reduce_s for _, r in rows]
    solve_t = [r.t_solve_s for _, r in rows]
    repair_t = [r.t_repair_s for _, r in rows]
    x = range(len(labels))
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(labels)), 4))
    _dark_axes(ax)
    ax.bar(x, reduce_t, color=COLOUR_REDUCTION, label="reduce")
    ax.bar(x, solve_t, bottom=reduce_t, color=COLOUR_SOLVE, label="solve")
    bottoms = [a + b for a, b in zip(reduce_t, solve_t)]
    ax.bar(x, repair_t, bottom=bottoms, color=COLOUR_REPAIR, label="repair")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=30, ha="right", color=COLOUR_TEXT)
    ax.set_ylabel("wall-clock seconds per stage")
    ax.set_title(f"{instance_name}: where the time goes, by stage")
    ax.legend(facecolor=COLOUR_BACKGROUND, labelcolor=COLOUR_TEXT)
    fig.tight_layout()
    return _save(fig, output_path)


__all__ = [
    "plot_kernel_size",
    "plot_matrix_stage_time",
    "plot_matrix_value",
    "plot_fraction_removed",
]
