"""The toy end-to-end sweep: every problem class times every installed
backend, both reduction arms, on one small random weighted graph, with
feasibility checked by the independent checker and the exact backend
pinned to the bitmask reference engines.

This is the whole-system soundness gate the component tests do not
give: a change that leaves every module test green but breaks a
combination (a backend that stops reaching a problem, a decode that
flips a convention, a budget check that fires where it should not)
fails here on a 12-vertex instance in seconds. The graph carries
random non-unit weights on purpose, so the weighted problems exercise
their weighted objective rather than degenerate to cardinality.
"""

from __future__ import annotations

import networkx as nx
import pytest

from qoregraph.check import check_solution
from qoregraph.problems.classes import PROBLEM_CLASSES
from qoregraph.pipeline import solve
from qoregraph.solvers.dispatch import (
    ALWAYS_INSTALLED_COVERAGE_SOLVERS,
    ALWAYS_INSTALLED_IS_SOLVERS,
    ALWAYS_INSTALLED_MAXCUT_SOLVERS,
)
from qoregraph.solvers.exact import (
    exact_max_clique,
    exact_max_coverage,
    exact_max_cut,
    exact_max_independent_set,
    exact_min_vertex_cover,
)

TOY_N = 12
TOY_BUDGET = 16  # covers the full toy graph, so qaoa runs on both arms
TOY_COVERAGE_BUDGET = 5  # a real constraint (well under TOY_N), so maxcover exercises it for real


def _toy_graph() -> nx.Graph:
    graph = nx.erdos_renyi_graph(TOY_N, 0.35, seed=7)
    # Random integer weights 1..9, seeded through the generator above:
    # a second seeded pass assigns them deterministically per edge order.
    import random

    rng = random.Random(11)
    for node in graph.nodes:
        graph.nodes[node]["weight"] = rng.randint(1, 9)
    return graph


def _installed_backends(problem: str) -> tuple[str, ...]:
    engine = PROBLEM_CLASSES[problem].solved_as
    if engine == "maxcut":
        base = ALWAYS_INSTALLED_MAXCUT_SOLVERS
    elif engine == "coverage":
        base = ALWAYS_INSTALLED_COVERAGE_SOLVERS
    else:
        base = ALWAYS_INSTALLED_IS_SOLVERS
    # qaoa is deliberately outside the unattended defaults (budget-gated);
    # the toy fits the budget, so this sweep includes it explicitly.
    return base + ("qaoa",)


@pytest.mark.parametrize("problem", tuple(PROBLEM_CLASSES))
def test_every_backend_solves_every_problem_feasibly_on_both_arms(problem):
    graph = _toy_graph()
    # coverage has no reduce stage either, the same reason maxcut does
    # not (problems/classes.py's own why_no_reduction states why).
    arms = (True,) if problem in ("maxcut", "maxcover") else (True, False)
    budget = TOY_COVERAGE_BUDGET if problem == "maxcover" else None
    for solver in _installed_backends(problem):
        for reduced in arms:
            result = solve(
                graph, problem, solver=solver, seed=1, reduce=reduced, qubit_budget=TOY_BUDGET, budget=budget
            )
            verdict = check_solution(graph, problem, result.solution, budget=budget)
            assert verdict.feasible, (
                f"{problem}/{solver}/reduce={reduced}: infeasible solution {sorted(result.solution, key=repr)}"
            )
            assert result.solver == solver
            assert result.value == pytest.approx(result.value)  # finite, not NaN


def test_exact_backend_matches_the_bitmask_reference_on_every_problem():
    graph = _toy_graph()
    # On a weighted input the cardinality problems read the node weights
    # too (weight defaults to 1 only when absent), so maxis coincides
    # with mwis and maxcl with mwcl here; the references reflect that
    # documented behaviour rather than a stripped copy of the graph.
    references = {
        "maxis": exact_max_independent_set(graph).value,
        "mwis": exact_max_independent_set(graph).value,
        "minvc": exact_min_vertex_cover(graph).value,
        "maxcl": exact_max_clique(graph).value,
        "mwcl": exact_max_clique(graph).value,
        "maxcut": exact_max_cut(graph)[1],
        "maxcover": exact_max_coverage(graph, TOY_COVERAGE_BUDGET).value,
    }
    for problem, reference in references.items():
        budget = TOY_COVERAGE_BUDGET if problem == "maxcover" else None
        result = solve(graph, problem, solver="highs", seed=1, qubit_budget=TOY_BUDGET, budget=budget)
        assert result.value == pytest.approx(reference), (
            f"{problem}: highs gave {result.value}, bitmask reference {reference}"
        )
    weighted_is = solve(graph, "maxis", solver="highs", seed=1).value
    assert weighted_is == pytest.approx(solve(graph, "mwis", solver="highs", seed=1).value)


def test_heuristic_backends_never_beat_the_exact_optimum():
    graph = _toy_graph()
    for problem, cls in PROBLEM_CLASSES.items():
        budget = TOY_COVERAGE_BUDGET if problem == "maxcover" else None
        exact_value = solve(graph, problem, solver="highs", seed=1, qubit_budget=TOY_BUDGET, budget=budget).value
        for solver in _installed_backends(problem):
            value = solve(
                graph, problem, solver=solver, seed=1, qubit_budget=TOY_BUDGET, budget=budget
            ).value
            if cls.goal == "maximise":
                assert value <= exact_value + 1e-9, f"{problem}/{solver} exceeded the optimum"
            else:
                assert value >= exact_value - 1e-9, f"{problem}/{solver} beat the exact minimum"


def test_weighted_problems_read_the_weights():
    # The weighted and unweighted variants must differ on this graph,
    # or the toy is not exercising the weighted objective at all.
    graph = _toy_graph()
    unweighted = nx.Graph((u, v) for u, v in graph.edges)
    mwis = solve(graph, "mwis", solver="highs", seed=1).value
    maxis_cardinality = exact_max_independent_set(unweighted).value
    assert mwis != pytest.approx(maxis_cardinality)


def test_npy_instance_route_end_to_end(tmp_path):
    import numpy as np

    from qoregraph.problems.instances import load_problem

    graph = _toy_graph()
    n = graph.number_of_nodes()
    matrix = np.zeros((n, n))
    for u, v in graph.edges:
        matrix[u, v] = matrix[v, u] = 1.0
    adjacency_path = tmp_path / "toy.npy"
    np.save(adjacency_path, matrix)
    toml_path = tmp_path / "toy_npy.toml"
    toml_path.write_text(
        f'name = "toy_npy"\nproblem = "maxis"\nfile = "{adjacency_path}"\nsolver = "highs"\n'
    )
    instance = load_problem(toml_path)
    built = instance.build_graph()
    assert built.number_of_edges() == graph.number_of_edges()
    result = solve(built, "maxis", solver="highs", seed=1)
    assert check_solution(built, "maxis", result.solution).feasible
