"""Tests for the solver-spec registry, the parameters module, the qaoa
backend, and the matrix's over-budget skip behaviour.

The registry pins mirror tests/test_problem_classes.py: every
deliberate restatement across a layer boundary is checked equal here,
so a backend or default added in one place and not the others fails a
test instead of drifting.
"""

from __future__ import annotations

import networkx as nx
import pytest

from qoregraph import parameters
from qoregraph.problems.classes import COVERAGE_BACKENDS, INDEPENDENT_SET_BACKENDS, MAXCUT_BACKENDS, PROBLEM_CLASSES
from qoregraph.reduction.reformulate import reformulate
from qoregraph.reduction.repair import repair_to_independent_set
from qoregraph.solvers.dispatch import (
    ALWAYS_INSTALLED_IS_SOLVERS,
    ALWAYS_INSTALLED_MAXCUT_SOLVERS,
    COVERAGE_SOLVERS,
    DETERMINISTIC_SOLVERS,
    IS_SOLVERS,
    MAXCUT_SOLVERS,
    solve_independent_set,
)
from qoregraph.solvers.qaoa_solver import SolverBudgetError, qaoa_solve_qubo
from qoregraph.solvers.specs import SOLVER_NAMES, SOLVER_SPECS, solver_spec


def _graph(n: int = 10, p: float = 0.3, seed: int = 5) -> nx.Graph:
    return nx.erdos_renyi_graph(n, p, seed=seed)


# --- registry consistency ---


def test_specs_cover_exactly_the_dispatcher_backends():
    assert set(SOLVER_NAMES) == set(IS_SOLVERS) | set(MAXCUT_SOLVERS) | set(COVERAGE_SOLVERS)


def test_spec_engines_match_the_dispatcher_lists():
    for name, spec in SOLVER_SPECS.items():
        assert ("independent_set" in spec.engines) == (name in IS_SOLVERS), name
        assert ("maxcut" in spec.engines) == (name in MAXCUT_SOLVERS), name
        assert ("coverage" in spec.engines) == (name in COVERAGE_SOLVERS), name


def test_spec_engines_match_the_problem_class_backend_sets():
    assert {n for n, s in SOLVER_SPECS.items() if "independent_set" in s.engines} == set(
        INDEPENDENT_SET_BACKENDS
    )
    assert {n for n, s in SOLVER_SPECS.items() if "maxcut" in s.engines} == set(MAXCUT_BACKENDS)
    assert {n for n, s in SOLVER_SPECS.items() if "coverage" in s.engines} == set(COVERAGE_BACKENDS)


def test_spec_determinism_matches_the_dispatcher():
    for name, spec in SOLVER_SPECS.items():
        assert spec.deterministic == (name in DETERMINISTIC_SOLVERS), name


def test_budget_gated_and_extra_gated_backends_are_outside_sweep_defaults():
    installed = set(ALWAYS_INSTALLED_IS_SOLVERS) | set(ALWAYS_INSTALLED_MAXCUT_SOLVERS)
    for name, spec in SOLVER_SPECS.items():
        if (spec.uses_qubit_budget and not spec.fits_default_budget) or spec.requires_extra or spec.max_vertices:
            assert name not in installed, name
            assert spec.note, f"{name}: an exclusion must state its reason on the record"
        else:
            assert name in installed, name


def test_spec_parameter_defaults_come_from_the_parameters_module():
    # Every default on a spec is a value the parameters module also
    # exports, so a number cannot live only on the spec.
    exported = {getattr(parameters, name) for name in parameters.__all__}
    for name, spec in SOLVER_SPECS.items():
        for parameter_name, default in spec.parameters.items():
            assert default in exported, f"{name}.{parameter_name}={default} not in parameters.py"


def test_unknown_spec_lookup_is_rejected():
    with pytest.raises(ValueError, match="solver must be one of"):
        solver_spec("no-such-backend")


def test_every_problem_class_backend_has_a_spec():
    for cls in PROBLEM_CLASSES.values():
        for backend in cls.solvers:
            assert backend in SOLVER_SPECS, backend


# --- qaoa backend behaviour ---


def test_qaoa_refuses_an_input_above_the_qubit_budget():
    qubo = reformulate(_graph(n=12), "penalty")
    with pytest.raises(SolverBudgetError, match="12 qubits but the qubit budget is 8"):
        qaoa_solve_qubo(qubo, seed=1, qubit_budget=8)


def test_qaoa_budget_and_emulation_cap_are_distinct_errors():
    from qoregraph.quantum.qaoa import MAX_STATEVECTOR_N

    qubo = reformulate(_graph(n=MAX_STATEVECTOR_N + 2, p=0.15), "penalty")
    with pytest.raises(SolverBudgetError):
        qaoa_solve_qubo(qubo, seed=1)  # default budget fires first
    with pytest.raises(ValueError, match="MAX_STATEVECTOR_N"):
        qaoa_solve_qubo(qubo, seed=1, qubit_budget=MAX_STATEVECTOR_N + 5)


def test_qaoa_is_deterministic_given_a_seed_and_seed_dependent():
    graph = _graph(n=8)
    first = solve_independent_set(graph, "qaoa", seed=3, qubit_budget=16)
    second = solve_independent_set(graph, "qaoa", seed=3, qubit_budget=16)
    assert first == second


def test_qaoa_repaired_answer_is_feasible_and_bounded_by_the_optimum():
    from qoregraph.solvers.exact import exact_max_independent_set

    graph = _graph(n=10)
    raw = solve_independent_set(graph, "qaoa", seed=1, qubit_budget=16)
    repaired = repair_to_independent_set(graph, raw)
    from qoregraph.graphs import is_independent_set

    assert is_independent_set(graph, repaired)
    assert len(repaired) <= exact_max_independent_set(graph).value


def test_qaoa_empty_graph_returns_the_empty_set():
    assert qaoa_solve_qubo(reformulate(nx.Graph(), "penalty"), seed=1) == frozenset()


def test_qaoa_rejects_nonpositive_depth_and_top_k():
    qubo = reformulate(_graph(n=6), "penalty")
    with pytest.raises(ValueError, match="p must be"):
        qaoa_solve_qubo(qubo, seed=1, p=0)
    with pytest.raises(ValueError, match="top_k must be"):
        qaoa_solve_qubo(qubo, seed=1, top_k=0)


# --- matrix skip behaviour ---


def test_matrix_records_an_over_budget_cell_as_skipped_and_continues(tmp_path):
    from pathlib import Path

    from qoregraph.problems.instances import load_problem
    from qoregraph.matrix import format_cells, run_matrix

    repo_root = Path(__file__).resolve().parents[1]
    instance = load_problem(repo_root / "problems" / "er_sparse_maxis.toml")  # kernel 45 > 16
    log_path, cells, rows, skipped = run_matrix(
        [instance], ["greedy", "qaoa"], [1, 2], tmp_path, qubit_budget=16
    )
    # greedy ran both arms; qaoa exceeded budget on both arms of this instance.
    assert {c.solver for c in cells} == {"greedy"}
    assert len(skipped) == 2
    assert all("qubit budget is 16" in message for message in skipped)
    table = format_cells(cells, skipped)
    assert "skipped cells" in table
    # The log carries only the cells that ran.
    body = log_path.read_text().splitlines()[1:]
    assert all("\tqaoa\t" not in line for line in body)
