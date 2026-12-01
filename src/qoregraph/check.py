"""Feasibility checking: mirrors the QOBLIB checkers, one predicate per
problem label.

A solution is validated against the problem it claims to solve before
it is reported anywhere, independent of which stage produced it,
because a repaired result is only as trustworthy as the check that
confirms it. Max-Cut has no infeasible bitstring, so its check always
passes and exists only so every problem label has one entry point.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx

from qoregraph.graphs import is_clique, is_independent_set, is_maximal_independent_set, is_vertex_cover
from qoregraph.problems.classes import problem_class


@dataclass(frozen=True)
class CheckResult:
    """feasible is a hard yes/no; maximal is reported where the problem
    has a maximality notion (MAXIS, MWIS, MAXCL, MWCL) and is None where
    it does not (MINVC has a minimality notion instead, not checked
    here, since checking a claimed solution is optimal is exact.py's or
    a baseline's job, not a feasibility check's)."""

    problem: str
    feasible: bool
    maximal: bool | None
    message: str


def check_solution(graph: nx.Graph, problem: str, solution, budget: int | None = None) -> CheckResult:
    """Validate solution against problem on graph.

    budget is required, and used, only for "maxcover" (a selection
    within budget vertices is feasible, one outside it is not); every
    other problem ignores it, accepted uniformly rather than only
    where relevant, so a caller iterating over several problems does
    not need to special-case which ones take it.

    Raises
    ------
    ValueError
        If problem is not one of the names this package solves, or if
        problem is "maxcover" and budget is not given.
    """
    solution = frozenset(solution)
    problem_class(problem)  # raises "problem must be one of ..." for an unknown name
    if problem in ("maxis", "mwis"):
        feasible = is_independent_set(graph, solution)
        maximal = is_maximal_independent_set(graph, solution) if feasible else False
        message = "a valid, maximal independent set" if maximal else (
            "independent but not maximal" if feasible else "not independent"
        )
        return CheckResult(problem, feasible, maximal, message)
    if problem in ("minvc", "mwvc"):
        feasible = is_vertex_cover(graph, solution)
        message = "a valid vertex cover" if feasible else "not a vertex cover: some edge is uncovered"
        return CheckResult(problem, feasible, None, message)
    if problem in ("maxcl", "mwcl"):
        feasible = is_clique(graph, solution)
        message = "a valid clique" if feasible else "not a clique: some pair is non-adjacent"
        return CheckResult(problem, feasible, None, message)
    if problem == "maxcut":
        feasible = solution <= frozenset(graph.nodes)
        message = "a valid cut side" if feasible else "contains a vertex outside the graph"
        return CheckResult(problem, feasible, None, message)
    if problem == "maxcover":
        if budget is None:
            raise ValueError("problem 'maxcover' needs budget to check feasibility")
        within_graph = solution <= frozenset(graph.nodes)
        within_budget = len(solution) <= budget
        feasible = within_graph and within_budget
        if not within_graph:
            message = "contains a vertex outside the graph"
        elif not within_budget:
            message = f"exceeds the budget: {len(solution)} vertices chosen, budget is {budget}"
        else:
            message = "a valid, within-budget selection"
        return CheckResult(problem, feasible, None, message)
    raise AssertionError(f"problem {problem!r} passed registry validation but has no checker branch")


__all__ = ["CheckResult", "check_solution"]
