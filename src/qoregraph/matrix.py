"""The ablation matrix: every solver backend, with and without the
reduce stage, over a seed sweep, in one command.

This is the comparison the rest of the package exists to make.
One run of run_matrix produces, per instance, the full grid of solver
times reduction arm, each cell solved through the same
qoregraph.solvers.dispatch entry point and the same repair stage the
pipeline itself uses, so a difference between cells is a difference
between methods, never between wirings. Per-stage wall-clock time is a
column, so the credit assignment between
pre-processing, solving, and post-processing is read off the table.

The reduction-arm axis is read from qoregraph.plans rather than
hardcoded here: every plan valid for an instance's own engine is swept,
the way the solver axis already sweeps every valid backend, so a
second plan landing in the registry (qoregraph.plans) reaches this table
by a data change, not a code change. Max-Cut currently has exactly 1
registered plan and therefore 1 arm; the independent-set family has 2
(default, no-reduce), which is why the table below still reads as a
2-arm comparison, a fact of what is registered today rather than a
limit hardcoded here.

Seed policy, stated once here and enforced below: a stochastic backend
is run once per seed in the requested sweep and aggregated as median
and interquartile range, because a single seed samples 1 draw of the
distribution the comparison is about; a deterministic backend (greedy,
greedy-weight, highs) is run once, because repeating a deterministic
run pads the table without adding information, and the aggregate row
marks it deterministic rather than leaving the single run to be
mistaken for an unswept stochastic one.

The median alone does not say whether an arm difference is readable, so
the table also names every backend whose 2 arms differ in median by no
more than the wider of their 2 interquartile ranges. The rule is
measured rather than assigned: on a 41-vertex kernel at mean degree 8,
the sign of the openjij-sa arm difference was taken over 6 disjoint
seed blocks at each of 3, 5, 9, 15, and 21 seeds, and at every one of
those counts some blocks read a difference and others read none, while
no block at any count read the difference the other way. Raising the
default seed count therefore does not make the sign readable, because
the underlying values are small integers and the median lands on a tie;
naming the unresolved pairs does.

Max-Cut instances run the solver axis only, with the reduction arm
fixed to off, because the package has no Max-Cut reduce stage (every
bitstring is already feasible, so there is nothing for a reduction rule
to certify as forced); the printed table states this beside the
instance rather than silently showing 1 arm.
"""

from __future__ import annotations

import pathlib
import statistics
from dataclasses import dataclass

from qoregraph.plans import plans_for_engine
from qoregraph.problems.classes import problem_class
from qoregraph.problems.instances import ProblemInstance
from qoregraph.pipeline import RunResult, solve
from qoregraph.reporting.log import output_tag
from qoregraph.solvers.dispatch import DETERMINISTIC_SOLVERS
from qoregraph.solvers.qaoa_solver import SolverBudgetError

MATRIX_LOG_COLUMNS = (
    "tag",
    "instance",
    "problem",
    "solver",
    "pipeline",
    "was_reduced",
    "seed",
    "value",
    "goal",
    "fraction_removed",
    "n_after_reduction",
    "n_before_reduction",
    "t_reduce_s",
    "t_solve_s",
    "t_repair_s",
    "t_total_s",
)


@dataclass(frozen=True)
class MatrixCell:
    """One aggregated cell of the matrix: an (instance, solver, arm)
    triple summarised over its seed sweep.

    runs is the number of rows aggregated: 1 for a deterministic
    backend, the seed count for a stochastic one. value_iqr is the
    interquartile range (75th minus 25th percentile) of value across
    the sweep, 0.0 by construction when runs is 1.
    """

    instance: str
    problem: str
    solver: str
    was_reduced: bool
    runs: int
    value_median: float
    value_iqr: float
    t_total_median_s: float
    fraction_removed: float
    n_after_reduction: int
    n_before_reduction: int
    pipeline: str = ""


def _quartile_spread(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    quartiles = statistics.quantiles(values, n=4, method="inclusive")
    return quartiles[2] - quartiles[0]


def seeds_for(solver: str, seeds: list[int]) -> list[int]:
    """The seed list a backend runs over: the full sweep for
    a stochastic backend, the first seed alone for a deterministic one."""
    if solver in DETERMINISTIC_SOLVERS:
        return seeds[:1]
    return seeds


def run_matrix(
    instances: list[ProblemInstance],
    solvers: list[str],
    seeds: list[int],
    output_dir,
    qubit_budget: int | None = None,
) -> tuple[pathlib.Path, list[MatrixCell], dict[str, list[tuple[str, RunResult]]], list[str]]:
    """Run the full grid and write <output_dir>/matrix_log.tsv.

    Returns the log path, the aggregated cells in run order, a mapping
    from instance name to that instance's (label, RunResult) rows for
    the first seed of each cell (for the figures), and the list of
    skipped-cell messages: a cell whose backend refuses the input for
    exceeding the qubit budget is recorded as skipped, with the
    backend's own message, rather than failing the whole sweep, so an
    unattended run of a budget-gated backend reports its contract
    violations in the output instead of dying on the first one.

    Raises
    ------
    ValueError
        If instances, solvers, or seeds is empty.
    """
    if not instances or not solvers or not seeds:
        raise ValueError("instances, solvers, and seeds must each be non-empty")

    output_dir = pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "matrix_log.tsv"
    is_new = not log_path.exists()

    cells: list[MatrixCell] = []
    first_seed_rows: dict[str, list[tuple[str, RunResult]]] = {}
    skipped: list[str] = []

    with open(log_path, "a", encoding="utf-8") as handle:
        if is_new:
            handle.write("\t".join(MATRIX_LOG_COLUMNS) + "\n")
        for instance in instances:
            graph = instance.build_graph()
            engine = problem_class(instance.problem).solved_as
            arm_plans = plans_for_engine(engine)
            first_seed_rows[instance.name] = []
            for solver in solvers:
                for arm_plan in arm_plans:
                    reduced = arm_plan.preprocess == "reduce"
                    results: list[RunResult] = []
                    arm_name = "reduce" if reduced else "noreduce"
                    try:
                        for seed in seeds_for(solver, seeds):
                            result = solve(
                                graph,
                                instance.problem,
                                solver=solver,
                                seed=seed,
                                pipeline=arm_plan.name,
                                qubit_budget=qubit_budget,
                                budget=instance.budget,
                            )
                            results.append(result)
                            # Each stage time is written to 6 decimal places, so
                            # the total is computed from the rounded values, and
                            # every row satisfies t_total_s = t_reduce_s +
                            # t_solve_s + t_repair_s exactly as printed; summing
                            # the unrounded floats instead leaves a rounding
                            # mismatch of up to 1.5 microseconds inside the row.
                            t_reduce = round(result.t_reduce_s, 6)
                            t_solve = round(result.t_solve_s, 6)
                            t_repair = round(result.t_repair_s, 6)
                            t_total = round(t_reduce + t_solve + t_repair, 6)
                            row = {
                                "tag": output_tag(instance, result),
                                "instance": instance.name,
                                "problem": result.problem,
                                "solver": solver,
                                "pipeline": result.pipeline,
                                "was_reduced": result.was_reduced,
                                "seed": result.seed,
                                "value": result.value,
                                "goal": result.goal,
                                "fraction_removed": result.fraction_removed,
                                "n_after_reduction": result.n_after_reduction,
                                "n_before_reduction": result.n_before_reduction,
                                "t_reduce_s": f"{t_reduce:.6f}",
                                "t_solve_s": f"{t_solve:.6f}",
                                "t_repair_s": f"{t_repair:.6f}",
                                "t_total_s": f"{t_total:.6f}",
                            }
                            handle.write("\t".join(str(row[c]) for c in MATRIX_LOG_COLUMNS) + "\n")
                    except SolverBudgetError as exc:
                        skipped.append(f"{instance.name} {solver} {arm_name}: {exc}")
                        continue
                    values = [r.value for r in results]
                    totals = [r.t_reduce_s + r.t_solve_s + r.t_repair_s for r in results]
                    cells.append(
                        MatrixCell(
                            instance=instance.name,
                            problem=instance.problem,
                            solver=solver,
                            was_reduced=results[0].was_reduced,
                            runs=len(results),
                            value_median=statistics.median(values),
                            value_iqr=_quartile_spread(values),
                            t_total_median_s=statistics.median(totals),
                            fraction_removed=results[0].fraction_removed,
                            n_after_reduction=results[0].n_after_reduction,
                            n_before_reduction=results[0].n_before_reduction,
                            pipeline=results[0].pipeline,
                        )
                    )
                    arm_label = "reduce" if results[0].was_reduced else "noreduce"
                    first_seed_rows[instance.name].append((f"{solver}/{arm_label}", results[0]))
    return log_path, cells, first_seed_rows, skipped


def _unresolved_arm_pairs(cells: list[MatrixCell]) -> list[str]:
    """The (instance, backend) pairs whose 2 arms differ in median but
    whose interquartile ranges overlap.

    A median difference smaller than the spread of either arm is a
    difference this sweep cannot resolve, and reading a sign off it is
    exactly the error a seed sweep exists to prevent: measured live on a
    41-vertex instance, an arm comparison that read one way at 3 seeds
    read the other way at 15. Deterministic backends are excluded,
    because their single run has no spread to compare against and their
    difference is exact.
    """
    by_pair: dict = {}
    for cell in cells:
        if cell.solver in DETERMINISTIC_SOLVERS:
            continue
        by_pair.setdefault((cell.instance, cell.problem, cell.solver), {})[cell.was_reduced] = cell

    out = []
    for (instance, _problem, solver), arms in sorted(by_pair.items()):
        if len(arms) != 2:
            continue
        reduce_cell, plain_cell = arms[True], arms[False]
        gap = abs(reduce_cell.value_median - plain_cell.value_median)
        if gap == 0.0:
            continue
        if gap <= max(reduce_cell.value_iqr, plain_cell.value_iqr):
            out.append(
                f"{instance} {solver}: reduce median {reduce_cell.value_median:.1f} "
                f"(iqr {reduce_cell.value_iqr:.1f}) against noreduce "
                f"{plain_cell.value_median:.1f} (iqr {plain_cell.value_iqr:.1f})"
            )
    return out


def format_cells(cells: list[MatrixCell], skipped: list[str] | None = None) -> str:
    """The aggregated matrix as one aligned plain-text table, 1 row per
    cell, deterministic backends marked as such in the runs column."""
    header = (
        f"{'instance':24s} {'problem':8s} {'solver':14s} {'arm':9s} "
        f"{'runs':>4s} {'median':>10s} {'iqr':>8s} {'t_median_s':>11s} {'n_after_reduction':>8s}"
    )
    lines = [header, "-" * len(header)]
    for cell in cells:
        arm = "reduce" if cell.was_reduced else "noreduce"
        runs = f"{cell.runs}" if cell.solver not in DETERMINISTIC_SOLVERS else f"{cell.runs}*"
        lines.append(
            f"{cell.instance:24s} {cell.problem:8s} {cell.solver:14s} {arm:9s} "
            f"{runs:>4s} {cell.value_median:>10.1f} {cell.value_iqr:>8.1f} "
            f"{cell.t_total_median_s:>11.4f} {cell.n_after_reduction:>8d}"
        )
    lines.append("* deterministic backend, run once by design; repeating it adds no information")

    empty_kernel = sorted({cell.instance for cell in cells if cell.was_reduced and cell.n_after_reduction == 0})
    if empty_kernel:
        lines.append("")
        lines.append(
            "reduce arm with n_after_reduction = 0 (the reduction resolved the instance, so every "
            "backend's value on that arm is the reduction's own answer and no solver ran): "
            + ", ".join(empty_kernel)
        )

    unresolved = _unresolved_arm_pairs(cells)
    if unresolved:
        lines.append("")
        lines.append(
            "arm difference not resolved at this seed count (the medians differ but the "
            "interquartile ranges overlap, so the sign is not readable from this sweep; "
            "raise --seeds):"
        )
        for message in unresolved:
            lines.append(f"  {message}")

    if skipped:
        lines.append("")
        lines.append("skipped cells (backend refused the input; the sweep continued):")
        for message in skipped:
            lines.append(f"  {message}")
    return "\n".join(lines)


__all__ = ["MATRIX_LOG_COLUMNS", "MatrixCell", "format_cells", "run_matrix", "seeds_for"]
