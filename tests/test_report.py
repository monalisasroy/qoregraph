"""Tests for output_tag and write_result_row."""

from __future__ import annotations

from qoregraph.pipeline import RunResult
from qoregraph.problems.instances import load_problem
from qoregraph.reporting.log import output_tag, write_result_row


def _instance(tmp_path, name, **overrides):
    fields = {"problem": "maxis", "generator": "erdos_renyi", "n": 10, "p": 0.3, "seed": 1}
    fields.update(overrides)
    lines = [f'{k} = {v!r}' if isinstance(v, str) else f"{k} = {v}" for k, v in fields.items()]
    path = tmp_path / f"{name}.toml"
    path.write_text("\n".join(lines) + "\n")
    return load_problem(path)


def test_output_tag_differs_across_a_seed_sweep(tmp_path):
    tags = {output_tag(_instance(tmp_path, f"i{seed}", seed=seed)) for seed in range(5)}
    assert len(tags) == 5


def test_output_tag_is_deterministic(tmp_path):
    instance = _instance(tmp_path, "same")
    assert output_tag(instance) == output_tag(instance)


def test_output_tag_differs_between_solvers(tmp_path):
    a = _instance(tmp_path, "a", solver="greedy")
    b = _instance(tmp_path, "b", solver="highs")
    assert output_tag(a) != output_tag(b)


def test_write_result_row_creates_header_once(tmp_path):
    instance = _instance(tmp_path, "demo")
    result = RunResult(
        problem="maxis", solution=frozenset({0, 1}), value=2.0, goal="maximise",
        fraction_removed=0.5, n_after_reduction=5, n_before_reduction=10,
    )
    output_dir = tmp_path / "results"
    path1 = write_result_row(result, instance, output_dir)
    path2 = write_result_row(result, instance, output_dir)
    assert path1 == path2
    lines = path1.read_text().splitlines()
    assert lines[0].split("\t")[0] == "tag"  # header appears exactly once
    assert len(lines) == 3  # header + 2 appended rows
    assert lines.count(lines[0]) == 1


def test_write_result_row_content_matches_result(tmp_path):
    instance = _instance(tmp_path, "content")
    result = RunResult(
        problem="minvc", solution=frozenset({2}), value=3.0, goal="minimise",
        fraction_removed=0.2, n_after_reduction=8, n_before_reduction=10,
    )
    path = write_result_row(result, instance, tmp_path / "results")
    header, row = path.read_text().splitlines()
    values = dict(zip(header.split("\t"), row.split("\t")))
    assert values["problem"] == "minvc"
    assert values["value"] == "3.0"
    assert values["goal"] == "minimise"
    assert values["n_after_reduction"] == "8"
