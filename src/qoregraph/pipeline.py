"""Orchestration: one call per problem label, routed to the shared
independent-set engine or to Max-Cut.

MAXIS and MWIS read the engine's independent set directly. MINVC reads
off its vertex complement. MAXCL and MWCL run the whole engine on the
complement graph, where a clique of the original graph is an independent
set of the complement, and need no further complementing of the vertex
set once the engine returns (graphs.complement is the only place this
package computes a complement, and it is exercised here, not
reimplemented). MAXCUT does not touch this engine at all; it has its
own module and its own solvers.

Every solver backend reaches the kernel through
qoregraph.solvers.dispatch, the same dispatcher the no-reduction baseline
uses, so the reduce-versus-not comparison the compare command reports is
an ablation of one pipeline. The reduce argument turns the kernelisation stage off for exactly
that ablation; repair always runs where the plan carries it, because an
infeasible answer is not an answer, and its time is reported as its own
stage so a backend that leans on repair is visible as such.

Which pre-processing and post-processing stages a run applies is a
named Plan (qoregraph.plans), not a bare boolean read only here: reduce
stays the direct low-level toggle for a caller that wants it, and plan
is the higher-level name that resolves to the same toggle plus
validates the combination against the problem's own engine, so
"no-reduce" is rejected outright for Max-Cut rather than silently
accepted as a no-op. A caller that passes neither still gets a plan
name on the result, inferred from (engine, reduce), so every RunResult
is self-describing regardless of which parameter the caller used.

Max-Cut carries its own reduce stage now, reduction/reduce_maxcut.py's
Rules 1 and 2, reachable only by naming pipeline="maxcut-reduce" directly:
the bare reduce boolean cannot reach it, because reduce defaults to
True and every existing Max-Cut caller that never named a plan must
see unchanged behaviour. _solve_maxcut is where this is decided.

The reformulation named on a ProblemInstance selects the QUBO route the
QUBO backends sample (dispatch uses the penalty route, the one that
encodes the independence constraint); the profit route is studied
directly by the reformulation-gap command.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import networkx as nx

from qoregraph.graphs import complement, total_node_weight
from qoregraph.plans import plan as get_plan
from qoregraph.plans import plan_for_reduce
from qoregraph.problems.classes import PROBLEM_CLASSES, problem_class
from qoregraph.problems.instances import ProblemInstance
from qoregraph.reduction.reduce import reconstruct_independent_set, reduce_independent_set
from qoregraph.reduction.repair import repair_to_independent_set, repair_to_independent_set_with_budget
from qoregraph.solvers.dispatch import solve_independent_set, solve_max_cut_side

# Derived from the problem-class registry, the one source of truth per
# problem (problems/classes.py); exported under their existing
# names for their existing readers rather than restated as literals.
IS_FAMILY = tuple(c.name for c in PROBLEM_CLASSES.values() if c.solved_as == "independent_set")
COMPLEMENT_PROBLEMS = tuple(c.name for c in PROBLEM_CLASSES.values() if c.uses_complement_graph)
MAXIMISE = tuple(c.name for c in PROBLEM_CLASSES.values() if c.goal == "maximise")
MINIMISE = tuple(c.name for c in PROBLEM_CLASSES.values() if c.goal == "minimise")


@dataclass(frozen=True)
class RunResult:
    """One resolved run: the answer, its value, and the accounting numbers.

    goal is "maximise" or "minimise", the direction value is optimised in, since
    MINVC is the one problem in this family where a smaller value is the
    better one. solver, seed, and reduced record the parameters the run
    used, so a log row is self-describing without the caller
    re-supplying them. plan names which pre-process/post-process
    combination governed the run (qoregraph.plans), resolved even when
    the caller passed reduce directly rather than naming a plan, so a
    log row states its own combination rather than leaving a reader to
    infer it from reduced alone. t_reduce_s, t_solve_s, and t_repair_s
    are wall-clock seconds per stage (time.perf_counter), so the credit
    assignment between pre-processing, solving, and post-processing is
    in the data rather than in prose; for Max-Cut, t_repair_s is always
    0.0, since Max-Cut has no repair stage under any plan (every
    bitstring is already feasible), and t_reduce_s is 0.0 under the
    plain maxcut plan and nonzero under maxcut-reduce (see
    _solve_maxcut). budget is None for every engine but coverage,
    where it records the constraint the run solved under, so a log row
    for maxcover is self-describing the same way solver and seed are.
    """

    problem: str
    solution: frozenset
    value: float
    goal: str
    fraction_removed: float
    n_after_reduction: int
    n_before_reduction: int
    solver: str = ""
    seed: int = 0
    was_reduced: bool = True
    t_reduce_s: float = 0.0
    t_solve_s: float = 0.0
    t_repair_s: float = 0.0
    pipeline: str = ""
    budget: int | None = None


def _solve_independent_set_family(
    graph: nx.Graph,
    problem: str,
    solver: str,
    seed: int,
    reduce: bool,
    qubit_budget: int | None,
    plan_name: str,
    dcqo_backend: str = "statevector",
    engine: str = "numpy",
    dcqo_method: str = "local_y",
    mps_bond_dimension: int = 8,
    budget: int | None = None,
) -> RunResult:
    cls = problem_class(problem)
    working = complement(graph) if cls.uses_complement_graph else graph

    # A budget forces reduce off rather than composing with it: some
    # reduction rules force a vertex into the solution outright (an
    # isolated vertex, for instance), and reconstruct_independent_set
    # adds every such forced vertex back after the kernel is solved,
    # which could push the final count past budget even when the
    # kernel-level repair itself stayed within it. Solving the full
    # graph directly is also the same setting the exact reference
    # used, so a budget-constrained run
    # stays directly comparable to that reference rather than to a
    # reduced one nothing else here has characterised yet.
    if budget is not None:
        reduce = False

    if reduce:
        t0 = time.perf_counter()
        reduction = reduce_independent_set(working)
        t_reduce = time.perf_counter() - t0
        kernel = reduction.kernel
        fraction_removed = reduction.fraction_removed
        n_after_reduction = reduction.n_after_reduction
    else:
        t_reduce = 0.0
        kernel = working
        fraction_removed = 0.0
        n_after_reduction = working.number_of_nodes()

    t0 = time.perf_counter()
    raw = solve_independent_set(
        kernel,
        solver,
        seed,
        qubit_budget=qubit_budget,
        dcqo_backend=dcqo_backend,
        engine=engine,
        dcqo_method=dcqo_method,
        mps_bond_dimension=mps_bond_dimension,
        budget=budget,
    )
    t_solve = time.perf_counter() - t0

    t0 = time.perf_counter()
    if budget is not None:
        kernel_solution = repair_to_independent_set_with_budget(kernel, raw, budget)
    else:
        kernel_solution = repair_to_independent_set(kernel, raw)
    if reduce:
        independent_set = reconstruct_independent_set(kernel_solution, reduction)
    else:
        independent_set = kernel_solution
    t_repair = time.perf_counter() - t0

    if cls.answer_from_independent_set == "other_vertices":
        # MINVC: the cover is the vertex complement of the independent set.
        solution = frozenset(graph.nodes) - independent_set
    else:
        # maxis, mwis: read directly. maxcl, mwcl: independent_set on the
        # complement graph is already the clique's own vertex set.
        solution = independent_set
    value = total_node_weight(graph, solution)
    goal = cls.goal

    return RunResult(
        problem=problem,
        solution=solution,
        value=value,
        goal=goal,
        fraction_removed=fraction_removed,
        n_after_reduction=n_after_reduction,
        n_before_reduction=working.number_of_nodes(),
        solver=solver,
        seed=seed,
        was_reduced=reduce,
        t_reduce_s=t_reduce,
        t_solve_s=t_solve,
        t_repair_s=t_repair,
        pipeline=plan_name,
    )


def _solve_maxcut(
    graph: nx.Graph,
    solver: str,
    seed: int,
    qubit_budget: int | None,
    reduce: bool,
    plan_name: str,
    dcqo_backend: str = "statevector",
    engine: str = "numpy",
    dcqo_method: str = "local_y",
    mps_bond_dimension: int = 8,
) -> RunResult:
    from qoregraph.graphs import cut_value
    from qoregraph.reduction.reduce_maxcut import reconstruct_max_cut_side, reduce_max_cut
    from qoregraph.solvers.exact import MAX_EXACT_N, exact_max_cut

    n_before_reduction = graph.number_of_nodes()

    if reduce:
        t0 = time.perf_counter()
        reduction = reduce_max_cut(graph)
        t_reduce = time.perf_counter() - t0
        working = reduction.kernel
        n_after_reduction = reduction.n_after_reduction
        fraction_removed = reduction.fraction_removed
    else:
        t_reduce = 0.0
        working = graph
        n_after_reduction = n_before_reduction
        fraction_removed = 0.0

    n = working.number_of_nodes()
    t0 = time.perf_counter()
    if n == 0:
        # A weighted-clique-free instance can resolve entirely by Rule 1
        # and Rule 2 alone; the bypass the independent-set family's own
        # reduce_independent_set already takes when its kernel is empty.
        kernel_side = frozenset()
    elif solver == "highs" and n <= MAX_EXACT_N:
        # No MILP formulation of Max-Cut is implemented (see maxcut.py);
        # "highs" on a small enough instance falls back to the exact
        # engine, which this comment states rather than hides. Past the
        # cap, dispatch runs local search under the same name.
        kernel_side, _ = exact_max_cut(working)
    else:
        kernel_side = solve_max_cut_side(
            working,
            solver,
            seed,
            qubit_budget=qubit_budget,
            dcqo_backend=dcqo_backend,
            engine=engine,
            dcqo_method=dcqo_method,
        mps_bond_dimension=mps_bond_dimension,
        )
    t_solve = time.perf_counter() - t0
    # the log names the solver that ran: "highs" past the exact cap is local search
    ran = "local-search" if solver == "highs" and n > MAX_EXACT_N else solver

    if reduce:
        side = reconstruct_max_cut_side(kernel_side, reduction)
    else:
        side = kernel_side
    # Recomputed directly on the full graph rather than trusting
    # kernel_value + reduction.contribution: this is the diagnostic that
    # certifies the claim, per the correctness gate, and it is what
    # tests/test_reduce_maxcut.py checks against exhaustively.
    value = cut_value(graph, side)

    return RunResult(
        problem="maxcut",
        solution=side,
        value=value,
        goal="maximise",
        fraction_removed=fraction_removed,
        n_after_reduction=n_after_reduction,
        n_before_reduction=n_before_reduction,
        solver=ran,
        seed=seed,
        was_reduced=reduce,
        t_reduce_s=t_reduce,
        t_solve_s=t_solve,
        t_repair_s=0.0,
        pipeline=plan_name,
    )


def _solve_coverage(
    graph: nx.Graph,
    budget: int,
    solver: str,
    seed: int,
    qubit_budget: int | None,
    plan_name: str,
    dcqo_backend: str = "statevector",
    engine: str = "numpy",
    dcqo_method: str = "local_y",
    mps_bond_dimension: int = 8,
) -> RunResult:
    from qoregraph.graphs import coverage_value
    from qoregraph.reduction.repair import repair_to_budget
    from qoregraph.solvers.dispatch import solve_coverage

    n_before_reduction = graph.number_of_nodes()

    t0 = time.perf_counter()
    raw = solve_coverage(
        graph,
        budget,
        solver,
        seed,
        qubit_budget=qubit_budget,
        dcqo_backend=dcqo_backend,
        engine=engine,
        dcqo_method=dcqo_method,
        mps_bond_dimension=mps_bond_dimension,
    )
    t_solve = time.perf_counter() - t0

    t0 = time.perf_counter()
    solution = repair_to_budget(graph, raw, budget)
    t_repair = time.perf_counter() - t0

    # Recomputed directly from graph's own edges, the same discipline
    # _solve_maxcut's own comment states for cut_value: this is the
    # diagnostic that certifies the claim, not the QUBO's own penalised
    # evaluate(), which coverage.py's docstring is explicit is a
    # different number (it includes the budget penalty term).
    value = coverage_value(graph, solution)

    return RunResult(
        problem="maxcover",
        solution=solution,
        value=value,
        goal="maximise",
        fraction_removed=0.0,
        n_after_reduction=n_before_reduction,
        n_before_reduction=n_before_reduction,
        solver=solver,
        seed=seed,
        was_reduced=False,
        t_reduce_s=0.0,
        t_solve_s=t_solve,
        t_repair_s=t_repair,
        pipeline=plan_name,
        budget=budget,
    )


def solve(
    graph: nx.Graph,
    problem: str,
    solver: str = "highs",
    seed: int = 1,
    reduce: bool = True,
    qubit_budget: int | None = None,
    pipeline: str | None = None,
    budget: int | None = None,
    dcqo_backend: str = "statevector",
    engine: str = "numpy",
    dcqo_method: str = "local_y",
    mps_bond_dimension: int = 8,
) -> RunResult:
    """Solve problem on graph with the named solver backend.

    qubit_budget caps, in vertices, what a quantum-circuit backend may
    attempt (default qoregraph.parameters.DEFAULT_QUBIT_BUDGET); only the
    qaoa-family backends consume it, and a kernel above budget raises
    SolverBudgetError with the numbers in the message, so the reduce
    stage's job, bringing the instance at or below budget, is checked
    exactly where the quantum stage starts. reduce turns the
    kernelisation stage off, the ablation arm the compare command
    compares against, for the independent-set family; for Max-Cut,
    reduce is ignored in favour of naming a plan directly (Max-Cut's
    default plan never reduces, so the bare reduce boolean cannot reach
    the new maxcut-reduce plan, and every existing caller's behaviour
    is unchanged), because Max-Cut's own reduce stage (Reduction Rules
    1 and 2, Ferizovic, Hespe, Lamm, Mnich, Schulz, and Strash,
    arXiv:1905.10902) is new enough that opting a caller into it
    silently, through a default already set to True, would be a
    behaviour change rather than a new capability. coverage ignores
    reduce entirely too, the same reason maxcut does: coverage has no
    reduce stage at all (problems/classes.py's own why_no_reduction
    states why), registered or otherwise.

    budget is the coverage engine's own constraint (at most budget
    vertices selected) and is required, and used, only when problem is
    "maxcover"; every other problem ignores it, a ValueError naming
    the gap rather than a silent no-op if "maxcover" is asked for
    without one, the same discipline qubit_budget's own SolverBudgetError
    applies to a quantum backend asked to exceed its own contract.

    dcqo_backend, engine, and dcqo_method reach solver="dcqo" and the
    qaoa-family backends exactly as qoregraph.solvers.dispatch documents
    them (dcqo_backend and dcqo_method affect only solver="dcqo"; engine
    affects qaoa, qaoa-layerwise, adapt-qaoa, and qaoa-mps); every other
    solver ignores whichever of the 3 does not apply to it.

    plan names a qoregraph.plans.Plan record instead of setting reduce
    directly: when given, it resolves to the same reduce toggle and is
    validated against problem's own engine first, so naming "no-reduce"
    for a Max-Cut problem is refused with the reason rather than
    silently accepted as a no-op; reduce is then ignored in favour of
    the plan's own preprocess field. This is the only way to reach
    maxcut-reduce. When plan is not given, the result's own plan field
    is still filled in, inferred from (engine, reduce), so every
    RunResult names its combination regardless of which parameter the
    caller used.

    Raises
    ------
    ValueError
        If problem is not one of the names this package solves; if
        plan is given and is either not a known plan name or not valid
        for problem's own engine; or if problem is "maxcover" and
        budget is not given.
    """
    cls = problem_class(problem)  # raises for an unknown name
    plan = pipeline
    if plan is not None:
        resolved = get_plan(plan)  # raises for an unknown plan name
        if cls.solved_as not in resolved.engines:
            raise ValueError(
                f"plan {plan!r} is valid for {resolved.engines}, not engine {cls.solved_as!r} "
                f"(problem {problem!r}); see qoregraph.plans.plans_for_engine"
            )
    else:
        resolved = plan_for_reduce(cls.solved_as, reduce)
    reduce = resolved.preprocess == "reduce"
    plan_name = resolved.name

    if cls.solved_as == "maxcut":
        return _solve_maxcut(
            graph, solver, seed, qubit_budget, reduce, plan_name, dcqo_backend, engine, dcqo_method, mps_bond_dimension
        )
    if cls.solved_as == "coverage":
        if budget is None:
            raise ValueError("problem 'maxcover' needs budget")
        return _solve_coverage(
            graph, budget, solver, seed, qubit_budget, plan_name, dcqo_backend, engine, dcqo_method, mps_bond_dimension
        )
    return _solve_independent_set_family(
        graph, problem, solver, seed, reduce, qubit_budget, plan_name, dcqo_backend, engine, dcqo_method,
        mps_bond_dimension, budget,
    )


def run_instance(
    instance: ProblemInstance,
    solver: str | None = None,
    reduce: bool = True,
    qubit_budget: int | None = None,
    pipeline: str | None = None,
    dcqo_backend: str = "statevector",
    engine: str = "numpy",
    dcqo_method: str = "local_y",
    mps_bond_dimension: int = 8,
) -> RunResult:
    """Build instance's graph and solve it; the function run.py's CLI calls.

    solver overrides the instance's own named solver when given; reduce
    and plan are passed through to solve, plan taking precedence over
    reduce exactly as solve itself documents. budget is always
    instance's own (problems/instances.py already requires it exactly
    for problem "maxcover" and refuses it everywhere else, so there is
    nothing for a caller here to override). dcqo_backend, engine, and
    dcqo_method are passed through to solve unchanged; see its own
    docstring for which solver each one reaches.
    """
    graph = instance.build_graph()
    chosen = solver if solver is not None else instance.solver
    return solve(
        graph,
        instance.problem,
        solver=chosen,
        seed=instance.seed,
        reduce=reduce,
        qubit_budget=qubit_budget,
        pipeline=pipeline,
        budget=instance.budget,
        dcqo_backend=dcqo_backend,
        engine=engine,
        dcqo_method=dcqo_method,
        mps_bond_dimension=mps_bond_dimension,
    )


__all__ = ["MAXIMISE", "MINIMISE", "RunResult", "run_instance", "solve"]
