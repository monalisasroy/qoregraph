"""Reporting: the output tag and the run-log row, kept out of run.py so
the entry file stays a thin dispatcher.

The output tag is built from a run's own resolved parameters, so 2 runs in the same sweep never collide on a
filename: 2 seeds, 2 solvers, or the 2 arms of the reduction ablation
each get their own tag. The run log is one tab-separated file per
output directory, 1 row appended per run, with a header written the
first time the file is created. Timing columns carry wall-clock seconds
per stage, written to 6 decimal places so a microsecond-scale stage is
distinguishable from a skipped one.
"""

from __future__ import annotations

import pathlib

from qoregraph.problems.instances import ProblemInstance
from qoregraph.pipeline import RunResult

RUN_LOG_COLUMNS = (
    "tag",
    "problem",
    "value",
    "goal",
    "fraction_removed",
    "n_after_reduction",
    "n_before_reduction",
    "solver",
    "seed",
    "pipeline",
    "was_reduced",
    "t_reduce_s",
    "t_solve_s",
    "t_repair_s",
)


def output_tag(instance: ProblemInstance, result: RunResult | None = None) -> str:
    """A filesystem-safe tag built from the run's own resolved fields.

    Without result the tag is built from the instance alone, the
    pre-existing behaviour every earlier log format used. With result
    the solver, seed, and reduction arm the run used override
    the instance's own defaults, so an override run and a default run
    of the same instance never share a tag, and the no-reduction arm is
    marked "noreduce" explicitly rather than being distinguishable only
    by its zero reduction fraction.
    """
    source = instance.generator if instance.generator is not None else pathlib.Path(instance.file).stem
    parts = [instance.problem, instance.name, source]
    if instance.n is not None:
        parts.append(f"n{instance.n}")
    if instance.p is not None:
        parts.append(f"p{instance.p}")
    if instance.d is not None:
        parts.append(f"d{instance.d}")
    seed = result.seed if result is not None and result.solver else instance.seed
    parts.append(f"seed{seed}")
    if instance.weight_seed is not None:
        parts.append(f"w{instance.weight_seed}")
    solver = result.solver if result is not None and result.solver else instance.solver
    parts.append(solver)
    if result is not None and not result.was_reduced and result.problem != "maxcut":
        parts.append("noreduce")
    return "_".join(parts)


def write_result_row(
    result: RunResult, instance: ProblemInstance, output_dir
) -> pathlib.Path:
    """Append 1 row for result to <output_dir>/run_log.tsv, header on first write."""
    output_dir = pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "run_log.tsv"
    is_new = not log_path.exists()
    row = {
        "tag": output_tag(instance, result),
        "problem": result.problem,
        "value": result.value,
        "goal": result.goal,
        "fraction_removed": result.fraction_removed,
        "n_after_reduction": result.n_after_reduction,
        "n_before_reduction": result.n_before_reduction,
        "solver": result.solver if result.solver else instance.solver,
        "seed": result.seed if result.solver else instance.seed,
        "pipeline": result.pipeline,
        "was_reduced": result.was_reduced,
        "t_reduce_s": f"{result.t_reduce_s:.6f}",
        "t_solve_s": f"{result.t_solve_s:.6f}",
        "t_repair_s": f"{result.t_repair_s:.6f}",
    }
    with open(log_path, "a", encoding="utf-8") as handle:
        if is_new:
            handle.write("\t".join(RUN_LOG_COLUMNS) + "\n")
        handle.write("\t".join(str(row[c]) for c in RUN_LOG_COLUMNS) + "\n")
    return log_path


__all__ = ["RUN_LOG_COLUMNS", "output_tag", "write_result_row"]
