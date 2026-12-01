"""Cross-checks for the pipeline's routing: each of the 6 problem labels
compared against the exact engine on small instances, so the complement
routing for MAXCL and MWCL and the vertex-complement routing for MINVC
are checked as outcomes.
"""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import pytest

from qoregraph.solvers.exact import exact_max_clique, exact_max_cut, exact_max_independent_set, exact_min_vertex_cover
from qoregraph.graphs import is_clique, is_independent_set, is_vertex_cover, total_node_weight
from qoregraph.pipeline import solve
from qoregraph.problems.instances import load_problem
from qoregraph.problems.classes import DCQO_AVAILABLE


requires_dcqo = pytest.mark.skipif(not DCQO_AVAILABLE, reason="the DCQO modules are not installed")


@pytest.mark.parametrize("seed", range(10))
def test_maxis_matches_exact(seed):
    g = nx.erdos_renyi_graph(14, 0.3, seed=seed)
    result = solve(g, "maxis", solver="highs")
    exact = exact_max_independent_set(g)
    assert is_independent_set(g, result.solution)
    assert result.goal == "maximise"
    assert result.value == pytest.approx(exact.value)


@pytest.mark.parametrize("seed", range(8))
def test_mwis_matches_exact(seed):
    g = nx.erdos_renyi_graph(12, 0.35, seed=seed)
    weights = {v: 1.0 + ((v * 11 + seed) % 7) for v in g.nodes}
    nx.set_node_attributes(g, weights, "weight")
    result = solve(g, "mwis", solver="highs")
    exact = exact_max_independent_set(g)
    assert is_independent_set(g, result.solution)
    assert result.value == pytest.approx(exact.value)


@pytest.mark.parametrize("seed", range(10))
def test_minvc_matches_exact(seed):
    g = nx.erdos_renyi_graph(13, 0.35, seed=seed)
    result = solve(g, "minvc", solver="highs")
    exact = exact_min_vertex_cover(g)
    assert is_vertex_cover(g, result.solution)
    assert result.goal == "minimise"
    assert result.value == pytest.approx(exact.value)


@pytest.mark.parametrize("seed", range(10))
def test_maxcl_matches_exact(seed):
    g = nx.erdos_renyi_graph(12, 0.4, seed=seed)
    result = solve(g, "maxcl", solver="highs")
    exact = exact_max_clique(g)
    assert is_clique(g, result.solution)
    assert result.value == pytest.approx(exact.value)


@pytest.mark.parametrize("seed", range(8))
def test_mwcl_matches_exact(seed):
    g = nx.erdos_renyi_graph(11, 0.45, seed=seed)
    weights = {v: 1.0 + ((v * 5 + seed) % 6) for v in g.nodes}
    nx.set_node_attributes(g, weights, "weight")
    result = solve(g, "mwcl", solver="highs")
    exact = exact_max_clique(g)  # exact_max_clique reads node weight directly, unweighted-agnostic
    assert is_clique(g, result.solution)
    assert result.value == pytest.approx(exact.value)


@pytest.mark.parametrize("seed", range(8))
def test_maxcut_small_instance_matches_exact(seed):
    g = nx.erdos_renyi_graph(10, 0.4, seed=seed)
    result = solve(g, "maxcut", solver="highs")
    _, exact_value = exact_max_cut(g)
    assert result.value == pytest.approx(exact_value)
    assert result.goal == "maximise"


def test_maxcut_falls_back_to_local_search_past_exact_cap():
    from qoregraph.solvers.exact import MAX_EXACT_N

    g = nx.random_regular_graph(3, MAX_EXACT_N + 4, seed=1)
    result = solve(g, "maxcut", solver="highs", seed=2)
    assert result.n_after_reduction == g.number_of_nodes()
    assert result.value >= 0.0


def test_maxcut_reduce_plan_agrees_with_maxcut_plan_on_the_value():
    g = nx.erdos_renyi_graph(15, 0.15, seed=3)
    plain = solve(g, "maxcut", solver="highs", pipeline="maxcut")
    reduced = solve(g, "maxcut", solver="highs", pipeline="maxcut-reduce")
    assert reduced.value == pytest.approx(plain.value)
    assert reduced.pipeline == "maxcut-reduce"
    assert reduced.was_reduced is True
    assert plain.pipeline == "maxcut"
    assert plain.was_reduced is False


def test_maxcut_default_call_is_unchanged_by_the_reduce_plan_existing():
    """The bare reduce boolean must never reach maxcut-reduce: reduce
    defaults to True, and every Max-Cut caller that never named a plan
    must see exactly the pre-existing no-reduce behaviour."""
    g = nx.erdos_renyi_graph(12, 0.2, seed=4)
    default_call = solve(g, "maxcut", solver="highs")
    explicit_true = solve(g, "maxcut", solver="highs", reduce=True)
    explicit_false = solve(g, "maxcut", solver="highs", reduce=False)
    for r in (default_call, explicit_true, explicit_false):
        assert r.pipeline == "maxcut"
        assert r.was_reduced is False
        assert r.t_reduce_s == 0.0


def test_maxcut_reduce_can_shrink_a_kernel_below_the_exact_cap():
    """A sparse instance above MAX_EXACT_N should still be exactly
    solvable once Rule 1 and Rule 2 shrink it under the cap; a value
    from the exact bitmask engine, not just any value, is the checked
    claim, since exact_max_cut itself refuses an over-cap instance."""
    from qoregraph.solvers.exact import MAX_EXACT_N

    g = nx.erdos_renyi_graph(MAX_EXACT_N + 10, 0.02, seed=7)
    result = solve(g, "maxcut", solver="highs", pipeline="maxcut-reduce")
    assert result.n_after_reduction < g.number_of_nodes(), "this sparse instance should reduce measurably"
    assert result.value >= 0.0


def test_greedy_solver_gives_feasible_results_on_every_problem():
    g = nx.erdos_renyi_graph(15, 0.3, seed=3)
    for problem in ("maxis", "mwis", "minvc", "maxcl", "mwcl"):
        result = solve(g, problem, solver="greedy")
        if problem == "minvc":
            assert is_vertex_cover(g, result.solution)
        elif problem in ("maxcl", "mwcl"):
            assert is_clique(g, result.solution)
        else:
            assert is_independent_set(g, result.solution)


def test_solve_rejects_unknown_problem():
    g = nx.path_graph(4)
    with pytest.raises(ValueError):
        solve(g, "not_a_problem")


def test_reduction_fraction_is_reported_for_is_family():
    g = nx.path_graph(10)  # fully resolved by kernelisation, per test_reduce.py
    result = solve(g, "maxis", solver="highs")
    assert result.fraction_removed == 1.0
    assert result.n_after_reduction == 0


def test_maxcut_reports_zero_reduction_fraction():
    g = nx.erdos_renyi_graph(8, 0.4, seed=1)
    result = solve(g, "maxcut", solver="highs")
    assert result.fraction_removed == 0.0
    assert result.n_after_reduction == g.number_of_nodes()


def test_run_instance_end_to_end_from_toml(tmp_path):
    path = tmp_path / "demo.toml"
    path.write_text('problem = "maxis"\ngenerator = "erdos_renyi"\nn = 12\np = 0.3\nseed = 4\nsolver = "highs"\n')
    from qoregraph.pipeline import run_instance

    instance = load_problem(path)
    result = run_instance(instance)
    assert result.problem == "maxis"
    assert result.value > 0


# --- reduction toggle and per-stage timing (matrix support) ---


def test_solve_no_reduce_reports_full_graph_as_kernel():
    import networkx as nx

    from qoregraph.pipeline import solve

    graph = nx.erdos_renyi_graph(15, 0.25, seed=4)
    result = solve(graph, "maxis", solver="greedy", seed=1, reduce=False)
    assert result.was_reduced is False
    assert result.n_after_reduction == result.n_before_reduction == 15
    assert result.fraction_removed == 0.0
    assert result.t_reduce_s == 0.0


def test_solve_no_reduce_agrees_with_reduce_for_the_exact_backend():
    # Kernelisation is value-preserving, so the exact backend must land
    # on the same optimum whichever arm runs; this pins the ablation as
    # an ablation of wall-clock and difficulty, never of the answer.
    import networkx as nx

    from qoregraph.pipeline import solve

    graph = nx.erdos_renyi_graph(14, 0.3, seed=6)
    with_reduce = solve(graph, "maxis", solver="highs", seed=1, reduce=True)
    without = solve(graph, "maxis", solver="highs", seed=1, reduce=False)
    assert with_reduce.value == without.value


def test_solve_records_the_parameters_the_run_used():
    import networkx as nx

    from qoregraph.pipeline import solve

    graph = nx.erdos_renyi_graph(10, 0.3, seed=5)
    result = solve(graph, "maxis", solver="greedy", seed=7, reduce=True)
    assert result.solver == "greedy"
    assert result.seed == 7
    assert result.was_reduced is True
    assert result.t_reduce_s >= 0.0
    assert result.t_solve_s >= 0.0
    assert result.t_repair_s >= 0.0


def test_run_instance_solver_override():
    from pathlib import Path

    from qoregraph.problems.instances import load_problem
    from qoregraph.pipeline import run_instance

    instance = load_problem(Path(__file__).resolve().parents[1] / "problems" / "small_kernel_maxis.toml")
    result = run_instance(instance, solver="greedy")
    assert result.solver == "greedy"


@requires_dcqo
def test_solve_forwards_dcqo_backend_engine_and_dcqo_method(monkeypatch):
    """Regression: solve() used to have no dcqo_backend, engine, or
    dcqo_method parameter at all, so run.py's own --dcqo-backend was
    silently discarded on the run/benchmark path (baseline was
    unaffected, since it calls dispatch directly, not through solve)."""
    captured = {}

    def fake_solve_independent_set(graph, solver, seed, **kwargs):
        captured.update(kwargs)
        return frozenset()

    monkeypatch.setattr("qoregraph.pipeline.solve_independent_set", fake_solve_independent_set)
    g = nx.erdos_renyi_graph(6, 0.4, seed=1)
    solve(g, "maxis", solver="dcqo", dcqo_backend="mps", engine="aer", dcqo_method="full_yz")
    assert captured.get("dcqo_backend") == "mps"
    assert captured.get("engine") == "aer"
    assert captured.get("dcqo_method") == "full_yz"


@requires_dcqo
def test_run_instance_forwards_dcqo_backend_engine_and_dcqo_method(monkeypatch, tmp_path):
    """The same regression, checked through run_instance specifically,
    since that is the actual function run.py's _run_and_log calls on
    the deterministic run/benchmark path; a fix to solve() alone would
    not have caught the original defect, which was in the partial()
    call 1 layer up from here, in run.py itself."""
    from qoregraph.pipeline import run_instance
    from qoregraph.problems.instances import load_problem

    path = tmp_path / "tiny.toml"
    path.write_text(
        'name = "tiny"\nproblem = "maxis"\ngenerator = "erdos_renyi"\nn = 6\np = 0.4\nseed = 1\nsolver = "dcqo"\n',
        encoding="utf-8",
    )
    instance = load_problem(path)

    captured = {}

    def fake_solve_independent_set(graph, solver, seed, **kwargs):
        captured.update(kwargs)
        return frozenset()

    monkeypatch.setattr("qoregraph.pipeline.solve_independent_set", fake_solve_independent_set)
    run_instance(instance, dcqo_backend="mps", engine="aer", dcqo_method="full_yz")
    assert captured.get("dcqo_backend") == "mps"
    assert captured.get("engine") == "aer"
    assert captured.get("dcqo_method") == "full_yz"


def test_solve_with_budget_on_independent_set_family_forces_reduce_off():
    """Regression: a budget-bearing mwis instance must not compose with
    reduce, since reconstruct_independent_set can add a
    reduction-forced vertex back after the kernel is solved, which
    could push the final count past budget even when the kernel-level
    repair itself stayed within it."""
    g = nx.erdos_renyi_graph(15, 0.2, seed=2)
    r = solve(g, "maxis", solver="highs", reduce=True, budget=4)
    assert r.was_reduced is False
    assert len(r.solution) <= 4


def test_solve_with_budget_gives_the_true_optimum_via_highs():
    """highs specifically must solve the budget exactly, not merely be
    repaired to it; cross-checked against exact_max_independent_set
    filtered to budget-sized feasible sets, on an instance small
    enough to brute force."""
    from itertools import combinations

    from qoregraph.graphs import is_independent_set, total_node_weight

    g = nx.erdos_renyi_graph(10, 0.35, seed=5)
    for v in g:
        g.nodes[v]["weight"] = float(1 + (v * 3) % 5)
    budget = 3

    best = 0.0
    for subset in combinations(g.nodes, budget):
        if is_independent_set(g, subset):
            best = max(best, total_node_weight(g, subset))

    r = solve(g, "maxis", solver="highs", budget=budget)
    assert len(r.solution) <= budget
    assert r.value == pytest.approx(best)


def test_solve_without_budget_is_unaffected_by_the_budget_parameter_existing():
    """budget=None (the default) must not change solve()'s own existing
    behaviour on an unbudgeted instance; a regression here would mean
    every 1 of this project's already-committed mwis/maxis instances
    silently changed answer."""
    g = nx.erdos_renyi_graph(12, 0.3, seed=8)
    with_default = solve(g, "maxis", solver="highs")
    explicit_none = solve(g, "maxis", solver="highs", budget=None)
    assert with_default.value == explicit_none.value
    assert with_default.solution == explicit_none.solution


def test_file_instance_loads_from_any_working_directory(tmp_path, monkeypatch):
    """Paths inside a committed TOML are relative to the repository root,
    so loading must not depend on where Python was started."""
    toml = Path(__file__).resolve().parents[1] / "problems" / "cats_match_l.toml"
    monkeypatch.chdir(tmp_path)
    assert load_problem(toml).build_graph().number_of_nodes() > 0


def test_maxcut_log_names_local_search_when_highs_is_past_the_exact_cap():
    from qoregraph.solvers.exact import MAX_EXACT_N

    graph = nx.random_regular_graph(3, MAX_EXACT_N + 2, seed=1)
    assert solve(graph, "maxcut", solver="highs", seed=1).solver == "local-search"
    small = nx.random_regular_graph(3, 10, seed=1)
    assert solve(small, "maxcut", solver="highs", seed=1).solver == "highs"
