"""The plan registry: one declarative record per pre-process/solve/
post-process combination this package runs, the composability seam.

pipeline.solve and matrix.run_matrix each hardcoded a single reduce-
solve-repair sequence, with the reduce stage toggled by a bare boolean
and no analogous seam for the post-processing stage or for Max-Cut,
which needs neither. Every plan named here is a frozen record stating
its pre-processing stage, its post-processing stage, and which solve
engines it applies to, sitting at the bottom of the import graph like
problems/classes.py and solvers/specs.py, so pipeline.py, matrix.py,
and run.py's CLI all read the same 1 source of truth for which
combinations exist and which problems accept them.

The package still carries exactly 1 pre-processing algorithm (the
6-rule reduction, reduce_independent_set) and 1 post-processing
algorithm (repair_to_independent_set); a Stage class hierarchy over a
set of size 1 is surface without return, the same rule
problems/classes.py's own docstring states for pre- and post-
processing there. A plan's preprocess and postprocess fields therefore
name a stage by string, read by pipeline.py's own stage dispatch, not
by an injected callable; pipeline.py still owns the 2 concrete
functions. The registry's job today is composing the combinations that
already exist declaratively rather than through pipeline.py's own
if-branches, so the day a second pre- or post-processing method lands
(struction rules, a Max-Cut contraction pass, a warm start that
rotates the initial state), it is a new Plan record and a new named
branch in pipeline.py's own stage dispatch, not a new boolean threaded
through every caller.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Plan:
    """One named pre-process/solve/post-process combination.

    preprocess and postprocess are stage names pipeline.py's own stage
    dispatch recognises ("reduce", "repair"), or None when the plan
    carries no such stage. engines lists which solve engines
    (problems/classes.py's own ProblemClass.solved_as values) the plan is
    valid for.
    """

    name: str
    preprocess: str | None
    postprocess: str | None
    engines: tuple[str, ...]
    note: str = ""


PLANS: dict[str, Plan] = {
    p.name: p
    for p in (
        Plan(
            name="default",
            preprocess="reduce",
            postprocess="repair",
            engines=("independent_set",),
            note=(
                "kernelise, solve the kernel, repair and reconstruct to the original graph; "
                "the plan every independent-set-family run uses unless told otherwise"
            ),
        ),
        Plan(
            name="no-reduce",
            preprocess=None,
            postprocess="repair",
            engines=("independent_set",),
            note=(
                "skip reduction, solve the full instance, repair; the ablation arm the "
                "compare command compares against the default plan"
            ),
        ),
        Plan(
            name="maxcut",
            preprocess=None,
            postprocess=None,
            engines=("maxcut",),
            note=(
                "no reduction, no repair; the plan every Max-Cut run has always used, kept "
                "registered first so it stays the default and no existing call site changes "
                "behaviour now that maxcut-reduce also exists"
            ),
        ),
        Plan(
            name="maxcut-reduce",
            preprocess="reduce",
            postprocess=None,
            engines=("maxcut",),
            note=(
                "kernelise by Reduction Rules 1 and 2 (Ferizovic, Hespe, Lamm, Mnich, Schulz, "
                "and Strash, arXiv:1905.10902), unweighted graphs only; no repair, since every "
                "bitstring is already feasible. The ablation arm the compare command compares "
                "against the maxcut plan, now that Max-Cut carries a reduce stage"
            ),
        ),
        Plan(
            name="coverage",
            preprocess=None,
            postprocess="repair",
            engines=("coverage",),
            note=(
                "no reduction stage exists for budgeted maximum coverage (problems/classes.py's "
                "own why_no_reduction states why); repair (reduction/repair.repair_to_budget) runs "
                "after every solve, enforcing the budget the way the independent-set family's repair "
                "enforces independence. The only plan registered for this engine"
            ),
        ),
    )
}

PLAN_NAMES = tuple(PLANS)


def plans_for_engine(engine: str) -> tuple[Plan, ...]:
    """Every plan valid for engine, in registry order."""
    return tuple(p for p in PLANS.values() if engine in p.engines)


def default_plan_for(engine: str) -> Plan:
    """The plan a caller gets when none is named: the first plan valid
    for engine in registry order.

    Raises
    ------
    ValueError
        If no plan is registered for engine.
    """
    matches = plans_for_engine(engine)
    if not matches:
        raise ValueError(f"no plan is registered for engine {engine!r}")
    return matches[0]


def plan(name: str) -> Plan:
    """The registry lookup every consumer routes through.

    Raises
    ------
    ValueError
        If name is not a known plan, naming the allowed set.
    """
    try:
        return PLANS[name]
    except KeyError:
        raise ValueError(f"plan must be one of {PLAN_NAMES}, got {name!r}") from None


def plan_for_reduce(engine: str, reduce: bool) -> Plan:
    """The plan that corresponds to the legacy reduce boolean, for a
    caller that passed reduce directly rather than naming a plan; every
    RunResult can then carry a plan name regardless of which parameter
    the caller used.

    maxcut always resolves to the no-reduce "maxcut" plan here,
    regardless of reduce: reduce defaults to True in pipeline.solve,
    and Max-Cut ignored it entirely before maxcut-reduce existed, so
    letting the boolean reach the new plan would silently change every
    caller that never named an engine-specific default. "maxcut-reduce"
    is reachable only by naming it explicitly through plan=. coverage
    resolves to its own "coverage" plan the same way, since it has no
    reduce stage at all, registered or otherwise.

    Raises
    ------
    ValueError
        If no matching plan is registered for engine.
    """
    if engine == "maxcut":
        return plan("maxcut")
    if engine == "coverage":
        return plan("coverage")
    return plan("default" if reduce else "no-reduce")


__all__ = [
    "PLANS",
    "PLAN_NAMES",
    "Plan",
    "default_plan_for",
    "plan",
    "plan_for_reduce",
    "plans_for_engine",
]
