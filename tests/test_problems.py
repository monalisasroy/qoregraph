"""Tests for the problem-instance manifest: the validation boundary and
graph materialisation.

Every rejected field, missing parameter, and impossible combination gets
its own file, matching the DIMACS loader tests in style, so the
validator's error paths are exercised directly.
"""

from __future__ import annotations

import pytest

from qoregraph.problems.instances import assign_synthetic_weights, load_problem, problem_paths


def _write(tmp_path, name, content):
    path = tmp_path / name
    path.write_text(content)
    return path


def test_loads_erdos_renyi_instance_with_all_fields(tmp_path):
    content = (
        'name = "er_demo"\n'
        'problem = "maxis"\n'
        'generator = "erdos_renyi"\n'
        "n = 12\n"
        "p = 0.3\n"
        "seed = 7\n"
        'reformulation = "profit-cover"\n'
        'solver = "greedy"\n'
        'output = "results/demo"\n'
    )
    path = _write(tmp_path, "er_demo.toml", content)
    instance = load_problem(path)
    assert instance.name == "er_demo"
    assert instance.problem == "maxis"
    assert instance.generator == "erdos_renyi"
    assert instance.n == 12
    assert instance.p == 0.3
    assert instance.seed == 7
    assert instance.reformulation == "profit-cover"
    assert instance.solver == "greedy"
    assert instance.output == "results/demo"


def test_loads_random_regular_instance(tmp_path):
    content = 'problem = "mwis"\ngenerator = "random_regular"\nn = 16\nd = 3\n'
    path = _write(tmp_path, "reg_demo.toml", content)
    instance = load_problem(path)
    assert instance.generator == "random_regular"
    assert instance.n == 16
    assert instance.d == 3
    assert instance.p is None


def test_defaults_applied_when_omitted(tmp_path):
    path = _write(tmp_path, "defaults.toml", 'problem = "maxcl"\ngenerator = "erdos_renyi"\nn = 8\np = 0.4\n')
    instance = load_problem(path)
    assert instance.name == "defaults"  # falls back to the file stem
    assert instance.seed == 1
    assert instance.reformulation == "penalty"
    assert instance.solver == "highs"
    assert instance.output == "results"
    assert instance.weight_seed is None


def test_loads_file_based_instance(tmp_path):
    dimacs = _write(tmp_path, "graph.clq", "p edge 3 2\ne 1 2\ne 2 3\n")
    path = _write(
        tmp_path, "file_demo.toml", f'problem = "maxcl"\nfile = "{dimacs}"\nsolver = "highs"\n'
    )
    instance = load_problem(path)
    assert instance.file == str(dimacs)
    assert instance.generator is None
    graph = instance.build_graph()
    assert graph.number_of_nodes() == 3


def test_build_graph_erdos_renyi_is_reproducible(tmp_path):
    path = _write(tmp_path, "repro.toml", 'problem = "maxis"\ngenerator = "erdos_renyi"\nn = 10\np = 0.4\nseed = 3\n')
    instance = load_problem(path)
    g1 = instance.build_graph()
    g2 = instance.build_graph()
    assert set(g1.edges) == set(g2.edges)


def test_weight_seed_assigns_reproducible_weights(tmp_path):
    path = _write(
        tmp_path,
        "weighted.toml",
        'problem = "mwis"\ngenerator = "erdos_renyi"\nn = 10\np = 0.3\nseed = 1\nweight_seed = 5\n',
    )
    instance = load_problem(path)
    g1 = instance.build_graph()
    g2 = instance.build_graph()
    weights1 = {v: g1.nodes[v]["weight"] for v in g1.nodes}
    weights2 = {v: g2.nodes[v]["weight"] for v in g2.nodes}
    assert weights1 == weights2
    assert all(1.0 <= w <= 10.0 for w in weights1.values())


def test_no_weight_seed_leaves_graph_unweighted(tmp_path):
    path = _write(tmp_path, "unweighted.toml", 'problem = "maxis"\ngenerator = "erdos_renyi"\nn = 8\np = 0.3\n')
    graph = load_problem(path).build_graph()
    assert not any("weight" in data for _, data in graph.nodes(data=True))


def test_assign_synthetic_weights_direct_reproducibility():
    import networkx as nx

    g1 = nx.path_graph(6)
    g2 = nx.path_graph(6)
    assign_synthetic_weights(g1, weight_seed=42)
    assign_synthetic_weights(g2, weight_seed=42)
    assert {v: g1.nodes[v]["weight"] for v in g1.nodes} == {v: g2.nodes[v]["weight"] for v in g2.nodes}


def test_rejects_unknown_field(tmp_path):
    path = _write(tmp_path, "bad.toml", 'problem = "maxis"\ngenerator = "erdos_renyi"\nn = 5\np = 0.3\ntypo_field = 1\n')
    with pytest.raises(ValueError, match="unrecognised problem field"):
        load_problem(path)


def test_rejects_unknown_problem(tmp_path):
    path = _write(tmp_path, "bad_problem.toml", 'problem = "notaproblem"\ngenerator = "erdos_renyi"\nn = 5\np = 0.3\n')
    with pytest.raises(ValueError, match="problem must be one of"):
        load_problem(path)


def test_rejects_neither_generator_nor_file(tmp_path):
    path = _write(tmp_path, "no_source.toml", 'problem = "maxis"\n')
    with pytest.raises(ValueError, match="exactly one of"):
        load_problem(path)


def test_rejects_both_generator_and_file(tmp_path):
    path = _write(
        tmp_path,
        "both_source.toml",
        'problem = "maxis"\ngenerator = "erdos_renyi"\nn = 5\np = 0.3\nfile = "x.clq"\n',
    )
    with pytest.raises(ValueError, match="exactly one of"):
        load_problem(path)


def test_rejects_erdos_renyi_missing_p(tmp_path):
    path = _write(tmp_path, "missing_p.toml", 'problem = "maxis"\ngenerator = "erdos_renyi"\nn = 5\n')
    with pytest.raises(ValueError, match="needs both 'n' and 'p'"):
        load_problem(path)


def test_rejects_erdos_renyi_given_d(tmp_path):
    path = _write(tmp_path, "extra_d.toml", 'problem = "maxis"\ngenerator = "erdos_renyi"\nn = 5\np = 0.3\nd = 3\n')
    with pytest.raises(ValueError, match="does not take 'd'"):
        load_problem(path)


def test_rejects_random_regular_missing_d(tmp_path):
    path = _write(tmp_path, "missing_d.toml", 'problem = "maxis"\ngenerator = "random_regular"\nn = 10\n')
    with pytest.raises(ValueError, match="needs both 'n' and 'd'"):
        load_problem(path)


def test_rejects_random_regular_given_p(tmp_path):
    path = _write(
        tmp_path, "extra_p.toml", 'problem = "maxis"\ngenerator = "random_regular"\nn = 10\nd = 3\np = 0.2\n'
    )
    with pytest.raises(ValueError, match="does not take 'p'"):
        load_problem(path)


def test_rejects_generator_params_alongside_file(tmp_path):
    path = _write(tmp_path, "file_with_n.toml", 'problem = "maxis"\nfile = "x.clq"\nn = 5\n')
    with pytest.raises(ValueError, match="do not apply to 'file'"):
        load_problem(path)


def test_rejects_unknown_generator(tmp_path):
    path = _write(tmp_path, "bad_gen.toml", 'problem = "maxis"\ngenerator = "barabasi_albert"\nn = 5\n')
    with pytest.raises(ValueError, match="generator must be one of"):
        load_problem(path)


def test_rejects_unknown_reformulation(tmp_path):
    path = _write(
        tmp_path,
        "bad_reform.toml",
        'problem = "maxis"\ngenerator = "erdos_renyi"\nn = 5\np = 0.3\nreformulation = "bogus"\n',
    )
    with pytest.raises(ValueError, match="reformulation must be one of"):
        load_problem(path)


def test_rejects_unknown_solver(tmp_path):
    path = _write(
        tmp_path,
        "bad_solver.toml",
        'problem = "maxis"\ngenerator = "erdos_renyi"\nn = 5\np = 0.3\nsolver = "quantum"\n',
    )
    with pytest.raises(ValueError, match="solver must be one of"):
        load_problem(path)


# --- problem_paths ---------------------------------------------------------


def test_problem_paths_resolves_by_name(tmp_path):
    (tmp_path / "alpha.toml").write_text('problem = "maxis"\ngenerator = "erdos_renyi"\nn = 5\np = 0.3\n')
    (tmp_path / "beta.toml").write_text('problem = "maxis"\ngenerator = "erdos_renyi"\nn = 5\np = 0.3\n')
    resolved = problem_paths(["alpha"], tmp_path)
    assert resolved == [tmp_path / "alpha.toml"]


def test_problem_paths_all_expands_to_every_file(tmp_path):
    (tmp_path / "alpha.toml").write_text('problem = "maxis"\ngenerator = "erdos_renyi"\nn = 5\np = 0.3\n')
    (tmp_path / "beta.toml").write_text('problem = "maxis"\ngenerator = "erdos_renyi"\nn = 5\np = 0.3\n')
    resolved = problem_paths(["all"], tmp_path)
    assert sorted(p.name for p in resolved) == ["alpha.toml", "beta.toml"]


def test_problem_paths_rejects_missing_name(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        problem_paths(["missing"], tmp_path)


def test_instance_name_must_equal_the_file_stem(tmp_path):
    """The name drives the output tag, so a name disagreeing with its
    file writes results under a heading the caller did not ask for; the
    loader rejects it by name rather than defaulting silently."""
    path = tmp_path / "on_disk.toml"
    path.write_text(
        'name = "declared_differently"\n'
        'problem = "maxis"\n'
        'generator = "erdos_renyi"\n'
        "n = 8\n"
        "p = 0.3\n"
        "seed = 1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must equal the file stem"):
        load_problem(path)


def test_instance_name_matching_the_stem_loads(tmp_path):
    path = tmp_path / "matching_name.toml"
    path.write_text(
        'name = "matching_name"\n'
        'problem = "maxis"\n'
        'generator = "erdos_renyi"\n'
        "n = 8\n"
        "p = 0.3\n"
        "seed = 1\n",
        encoding="utf-8",
    )
    assert load_problem(path).name == "matching_name"


def test_problem_paths_finds_a_subdirectory_instance_by_short_name(tmp_path):
    """gridcover and mosetti live one directory below problems/; a short
    name (no subfolder prefix) must reach them the same way a top-level
    instance already does, not only the explicit family/name form."""
    sub = tmp_path / "gridcover"
    sub.mkdir()
    (sub / "gridnet_demo.toml").write_text(
        'name = "gridnet_demo"\nproblem = "maxcover"\nfile = "does_not_matter.gph"\nbudget = 2\nsolver = "highs"\n'
    )
    resolved = problem_paths(["gridnet_demo"], tmp_path)
    assert resolved == [sub / "gridnet_demo.toml"]


def test_problem_paths_all_includes_subdirectory_instances(tmp_path):
    """The regression this pins: 'all' must not silently omit every
    instance stored 1 directory below problems/, which happened before
    because the expansion globbed only the top level."""
    (tmp_path / "alpha.toml").write_text('problem = "maxis"\ngenerator = "erdos_renyi"\nn = 5\np = 0.3\n')
    sub = tmp_path / "mosetti"
    sub.mkdir()
    (sub / "wflo_demo.toml").write_text(
        'name = "wflo_demo"\nproblem = "mwis"\ngenerator = "erdos_renyi"\nn = 5\np = 0.3\n'
    )
    resolved = problem_paths(["all"], tmp_path)
    assert sorted(p.name for p in resolved) == ["alpha.toml", "wflo_demo.toml"]


def test_problem_paths_prefers_top_level_over_a_subdirectory_match(tmp_path):
    """A name already committed at the top level must keep resolving
    there unchanged, even if a same-named file also exists 1 directory
    down; the recursive fallback only fires when the top level misses."""
    (tmp_path / "shared_name.toml").write_text('problem = "maxis"\ngenerator = "erdos_renyi"\nn = 5\np = 0.3\n')
    sub = tmp_path / "gridcover"
    sub.mkdir()
    (sub / "shared_name.toml").write_text(
        'name = "shared_name"\nproblem = "maxcover"\nfile = "does_not_matter.gph"\nbudget = 2\nsolver = "highs"\n'
    )
    resolved = problem_paths(["shared_name"], tmp_path)
    assert resolved == [tmp_path / "shared_name.toml"]


def test_problem_paths_refuses_an_ambiguous_name_in_2_subdirectories(tmp_path):
    """A name absent at the top level but present in more than 1
    subdirectory is refused by name, not silently resolved to whichever
    1 os.walk happens to visit first."""
    for family in ("gridcover", "mosetti"):
        sub = tmp_path / family
        sub.mkdir()
        (sub / "ambiguous.toml").write_text(
            'name = "ambiguous"\nproblem = "maxcover"\nfile = "does_not_matter.gph"\nbudget = 2\nsolver = "highs"\n'
        )
    with pytest.raises(ValueError, match="more than 1 place"):
        problem_paths(["ambiguous"], tmp_path)


def test_budget_is_optional_on_the_independent_set_family(tmp_path):
    """Regression: budget on a non-maxcover instance used to be refused
    unconditionally; the independent-set family now accepts it
    optionally (a cardinality cap, reduction.repair.
    repair_to_independent_set_with_budget), while every other engine's
    own rule (required for maxcover, refused for maxcut) is unchanged."""
    path = tmp_path / "budgeted_mwis.toml"
    path.write_text(
        'name = "budgeted_mwis"\nproblem = "mwis"\ngenerator = "erdos_renyi"\nn = 8\np = 0.3\nbudget = 3\n',
        encoding="utf-8",
    )
    instance = load_problem(path)
    assert instance.budget == 3


def test_budget_still_refused_on_maxcut(tmp_path):
    path = tmp_path / "budgeted_maxcut.toml"
    path.write_text(
        'name = "budgeted_maxcut"\nproblem = "maxcut"\ngenerator = "erdos_renyi"\nn = 8\np = 0.3\nbudget = 3\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="applies only to problem 'maxcover' or the independent-set family"):
        load_problem(path)


def test_budget_still_required_on_maxcover(tmp_path):
    path = tmp_path / "unbudgeted_maxcover.toml"
    path.write_text(
        'name = "unbudgeted_maxcover"\nproblem = "maxcover"\ngenerator = "erdos_renyi"\nn = 8\np = 0.3\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="needs 'budget'"):
        load_problem(path)


def test_budget_none_by_default_on_the_independent_set_family(tmp_path):
    """Every mwis/maxis/mwvc/minvc/mwcl/maxcl instance without a budget
    field must keep behaving exactly as before this change: budget is
    None, not accidentally 0 or unset in a way that changes solve()'s
    own reduce-forced-off branch."""
    path = tmp_path / "unbudgeted_mwis.toml"
    path.write_text(
        'name = "unbudgeted_mwis"\nproblem = "mwis"\ngenerator = "erdos_renyi"\nn = 8\np = 0.3\n',
        encoding="utf-8",
    )
    instance = load_problem(path)
    assert instance.budget is None


def test_budget_rejects_non_positive_on_the_independent_set_family(tmp_path):
    path = tmp_path / "bad_budget.toml"
    path.write_text(
        'name = "bad_budget"\nproblem = "mwis"\ngenerator = "erdos_renyi"\nn = 8\np = 0.3\nbudget = 0\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must be a positive integer"):
        load_problem(path)


def test_wflo_square_100_instances_load_and_match_certified_optima():
    """Regression for the 2 new density-decoupled, size-matched
    instances (100 candidates, adjacency radius 1 and 2 respectively):
    pins the certified highs value so a future edit to the generator
    or its committed weights file cannot silently drift either."""
    from qoregraph.solvers.baselines import highs_max_independent_set

    cases = [
        ("wflo_square_100_w", 25, 9470.11732),
        ("wflo_square_100_w_r2", 16, 6085.552088),
    ]
    for name, expected_n, expected_value in cases:
        instance = load_problem(f"problems/{name}.toml")
        graph = instance.build_graph()
        chosen = highs_max_independent_set(graph)
        assert len(chosen) == expected_n
        total = sum(graph.nodes[v]["weight"] for v in chosen)
        assert total == pytest.approx(expected_value, rel=1e-6)
