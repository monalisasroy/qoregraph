"""Tests for qoregraph.plans: the registry every problem's pre-process/
solve/post-process combination reads, and the pins that keep it
consistent with the problem-class registry and with the stage names
pipeline.py's own solve function recognises.
"""

from __future__ import annotations

import networkx as nx
import pytest

from qoregraph.pipeline import solve
from qoregraph.plans import PLAN_NAMES, PLANS, default_plan_for, plan, plan_for_reduce, plans_for_engine
from qoregraph.problems.classes import PROBLEM_CLASSES

RECOGNISED_STAGES = {None, "reduce", "repair"}


def test_every_engine_used_by_a_problem_has_at_least_1_registered_plan():
    engines = {cls.solved_as for cls in PROBLEM_CLASSES.values()}
    for engine in engines:
        assert plans_for_engine(engine), f"no plan registered for engine {engine!r}"


def test_every_plan_names_only_stages_pipeline_solve_recognises():
    for p in PLANS.values():
        assert p.preprocess in RECOGNISED_STAGES, f"{p.name}: unrecognised preprocess {p.preprocess!r}"
        assert p.postprocess in RECOGNISED_STAGES, f"{p.name}: unrecognised postprocess {p.postprocess!r}"


def test_maxcut_engine_has_2_registered_plans_the_no_reduce_one_first():
    matches = plans_for_engine("maxcut")
    assert len(matches) == 2
    assert matches[0].name == "maxcut"
    assert matches[0].preprocess is None
    assert matches[0].postprocess is None
    assert matches[1].name == "maxcut-reduce"
    assert matches[1].preprocess == "reduce"
    assert matches[1].postprocess is None


def test_default_plan_for_independent_set_reduces():
    assert default_plan_for("independent_set").preprocess == "reduce"


def test_default_plan_for_maxcut_is_the_maxcut_plan():
    assert default_plan_for("maxcut").name == "maxcut"


def test_default_plan_for_unregistered_engine_raises():
    with pytest.raises(ValueError, match="no plan is registered"):
        default_plan_for("not-an-engine")


def test_plan_lookup_rejects_an_unknown_name():
    with pytest.raises(ValueError, match="plan must be one of"):
        plan("bogus")


def test_plan_lookup_names_the_allowed_set_in_the_message():
    with pytest.raises(ValueError) as excinfo:
        plan("bogus")
    for name in PLAN_NAMES:
        assert name in str(excinfo.value)


def test_plan_for_reduce_round_trips_both_directions():
    assert plan_for_reduce("independent_set", True).name == "default"
    assert plan_for_reduce("independent_set", False).name == "no-reduce"
    assert plan_for_reduce("maxcut", True).name == "maxcut"
    assert plan_for_reduce("maxcut", False).name == "maxcut"


# --- wiring into pipeline.solve --------------------------------------------


def _graph(n=12, p=0.3, seed=1):
    g = nx.erdos_renyi_graph(n, p, seed=seed)
    nx.set_node_attributes(g, {v: float(1 + v % 4) for v in g}, "weight")
    return g


def test_plan_default_agrees_exactly_with_reduce_true():
    g = _graph()
    by_plan = solve(g, "maxis", solver="highs", pipeline="default")
    by_reduce = solve(g, "maxis", solver="highs", reduce=True)
    assert by_plan.value == by_reduce.value
    assert by_plan.solution == by_reduce.solution
    assert by_plan.was_reduced == by_reduce.was_reduced is True
    assert by_plan.pipeline == by_reduce.pipeline == "default"


def test_plan_no_reduce_agrees_exactly_with_reduce_false():
    g = _graph()
    by_plan = solve(g, "maxis", solver="highs", pipeline="no-reduce")
    by_reduce = solve(g, "maxis", solver="highs", reduce=False)
    assert by_plan.value == by_reduce.value
    assert by_plan.solution == by_reduce.solution
    assert by_plan.was_reduced == by_reduce.was_reduced is False
    assert by_plan.pipeline == by_reduce.pipeline == "no-reduce"


def test_unnamed_plan_is_still_inferred_on_the_result():
    g = _graph()
    r = solve(g, "mwvc", solver="highs")  # no pipeline=, no reduce= given (reduce defaults True)
    assert r.pipeline == "default"
    r2 = solve(g, "mwvc", solver="highs", reduce=False)
    assert r2.pipeline == "no-reduce"


def test_maxcut_result_always_carries_the_maxcut_plan():
    g = _graph()
    r = solve(g, "maxcut", solver="highs")
    assert r.pipeline == "maxcut"
    r2 = solve(g, "maxcut", solver="highs", pipeline="maxcut")
    assert r2.pipeline == "maxcut"


def test_plan_invalid_for_the_problems_engine_is_refused():
    g = _graph()
    with pytest.raises(ValueError, match="not engine"):
        solve(g, "maxcut", solver="highs", pipeline="no-reduce")
    with pytest.raises(ValueError, match="not engine"):
        solve(g, "maxis", solver="highs", pipeline="maxcut")


def test_unknown_plan_name_is_refused_before_any_solve_work():
    g = _graph()
    with pytest.raises(ValueError, match="plan must be one of"):
        solve(g, "maxis", solver="highs", pipeline="bogus")


# --- wiring into matrix.run_matrix -----------------------------------------


def test_matrix_sweeps_every_plan_registered_for_the_instances_engine(tmp_path):
    from qoregraph.matrix import run_matrix
    from qoregraph.problems.instances import ProblemInstance

    instance = ProblemInstance(
        name="plan_test_is",
        problem="maxis",
        generator="erdos_renyi",
        file=None,
        n=12,
        p=0.3,
        d=None,
        seed=1,
        weight_seed=None,
        weights=None,
        reformulation="penalty",
        solver="highs",
        output="plan_test_is",
    )
    _, cells, _, _ = run_matrix([instance], ["highs"], [1], tmp_path)
    plans_seen = {c.pipeline for c in cells}
    assert plans_seen == {"default", "no-reduce"}


def test_matrix_maxcut_sweeps_both_registered_plans(tmp_path):
    from qoregraph.matrix import run_matrix
    from qoregraph.problems.instances import ProblemInstance

    instance = ProblemInstance(
        name="plan_test_maxcut",
        problem="maxcut",
        generator="erdos_renyi",
        file=None,
        n=12,
        p=0.3,
        d=None,
        seed=1,
        weight_seed=None,
        weights=None,
        reformulation="",
        solver="highs",
        output="plan_test_maxcut",
    )
    _, cells, _, _ = run_matrix([instance], ["highs"], [1], tmp_path)
    assert {c.pipeline for c in cells} == {"maxcut", "maxcut-reduce"}
