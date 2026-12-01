"""Tests for qoregraph.problems.classes: the registry every other
module reads, and the pins that keep its deliberate restatements equal
to their counterparts.

The registry sits at the bottom of the import graph and restates the
backend name tuples from qoregraph.solvers.dispatch as literals, so the
core layer imports nothing from the solver layer; these tests are the
mechanism that turns that duplication from a drift risk into a checked
invariant. A backend added in one place and not the other fails here.
"""

from __future__ import annotations

import pytest

from qoregraph.problems.classes import (
    COVERAGE_BACKENDS,
    COVERAGE_SWEEP_DEFAULTS,
    INDEPENDENT_SET_BACKENDS,
    INDEPENDENT_SET_SWEEP_DEFAULTS,
    MAXCUT_BACKENDS,
    MAXCUT_SWEEP_DEFAULTS,
    PROBLEM_CLASSES,
    PROBLEM_NAMES,
    problem_class,
)
from qoregraph.solvers.dispatch import (
    ALWAYS_INSTALLED_COVERAGE_SOLVERS,
    ALWAYS_INSTALLED_IS_SOLVERS,
    ALWAYS_INSTALLED_MAXCUT_SOLVERS,
    COVERAGE_SOLVERS,
    IS_SOLVERS,
    MAXCUT_SOLVERS,
)
from qoregraph.reduction.reformulate import ROUTES


def test_registry_backend_lists_match_the_dispatcher_exactly():
    assert INDEPENDENT_SET_BACKENDS == IS_SOLVERS
    assert MAXCUT_BACKENDS == MAXCUT_SOLVERS
    assert COVERAGE_BACKENDS == COVERAGE_SOLVERS
    assert INDEPENDENT_SET_SWEEP_DEFAULTS == ALWAYS_INSTALLED_IS_SOLVERS
    assert MAXCUT_SWEEP_DEFAULTS == ALWAYS_INSTALLED_MAXCUT_SOLVERS
    assert COVERAGE_SWEEP_DEFAULTS == ALWAYS_INSTALLED_COVERAGE_SOLVERS


def test_registry_matches_the_pipeline_derived_constants():
    from qoregraph.pipeline import COMPLEMENT_PROBLEMS, IS_FAMILY, MAXIMISE, MINIMISE

    assert set(IS_FAMILY) == {c.name for c in PROBLEM_CLASSES.values() if c.solved_as == "independent_set"}
    assert set(COMPLEMENT_PROBLEMS) == {"maxcl", "mwcl"}
    assert set(MAXIMISE) | set(MINIMISE) == set(PROBLEM_NAMES)
    assert set(MAXIMISE) & set(MINIMISE) == set()


def test_every_class_is_internally_consistent():
    for cls in PROBLEM_CLASSES.values():
        assert cls.goal in ("maximise", "minimise")
        assert cls.solved_as in ("independent_set", "maxcut", "coverage")
        assert cls.answer_from_independent_set in ("same", "other_vertices")
        # The sweep default is the installable subset of the valid set.
        assert set(cls.default_solvers) <= set(cls.solvers)
        # A reduction note exists either way: the certificate when the
        # stage applies, the reason when it does not.
        assert cls.why_no_reduction
        if cls.solved_as in ("maxcut", "coverage"):
            assert not cls.can_reduce
            assert not cls.formulations
        else:
            assert cls.can_reduce
            assert set(cls.formulations) <= set(ROUTES)
            assert cls.default_formulation in cls.formulations


def test_only_the_cover_problems_read_the_vertex_complement():
    complementing = {n for n, c in PROBLEM_CLASSES.items() if c.answer_from_independent_set == "other_vertices"}
    assert complementing == {"minvc", "mwvc"}


def test_only_the_clique_problems_solve_on_the_complement_graph():
    assert {n for n, c in PROBLEM_CLASSES.items() if c.uses_complement_graph} == {"maxcl", "mwcl"}


def test_unknown_problem_is_rejected_with_the_allowed_set_named():
    with pytest.raises(ValueError, match="problem must be one of"):
        problem_class("no-such-problem")


def test_loader_accepts_any_registry_backend_as_an_instance_solver(tmp_path):
    # The defect this registry replaced: the loader's stale 2-name
    # tuple rejected the annealing backends the CLI itself ran. Any
    # backend valid for the problem is now valid in the instance file.
    from qoregraph.problems.instances import load_problem

    path = tmp_path / "annealer_owned.toml"
    path.write_text(
        'name = "annealer_owned"\nproblem = "maxis"\ngenerator = "erdos_renyi"\n'
        'n = 10\np = 0.3\nseed = 1\nsolver = "openjij-sqa"\n'
    )
    instance = load_problem(path)
    assert instance.solver == "openjij-sqa"


def test_loader_rejects_a_maxcut_backend_on_an_independent_set_problem(tmp_path):
    from qoregraph.problems.instances import load_problem

    path = tmp_path / "wrong_backend.toml"
    path.write_text(
        'name = "wrong_backend"\nproblem = "maxis"\ngenerator = "erdos_renyi"\n'
        'n = 10\np = 0.3\nseed = 1\nsolver = "vector-program"\n'
    )
    with pytest.raises(ValueError, match="solver must be one of"):
        load_problem(path)


def test_loader_rejects_an_explicit_reformulation_on_maxcut(tmp_path):
    from qoregraph.problems.instances import load_problem

    path = tmp_path / "cut_with_route.toml"
    path.write_text(
        'name = "cut_with_route"\nproblem = "maxcut"\ngenerator = "erdos_renyi"\n'
        'n = 10\np = 0.3\nseed = 1\nreformulation = "penalty"\n'
    )
    with pytest.raises(ValueError, match="no reformulation layer"):
        load_problem(path)
