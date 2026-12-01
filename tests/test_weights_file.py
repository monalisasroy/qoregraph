"""The weights field: node weights read from a file, validated at the boundary.

Covers the acceptance path (weights assigned in vertex order, read by the
MWIS pipeline) and every named rejection: count mismatch, a non-numeric
line, a non-positive value, and the contradictory combination with
weight_seed.
"""

from __future__ import annotations

import pathlib

import pytest

from qoregraph.problems import load_problem
from qoregraph.problems.instances import assign_weights_from_file
from qoregraph.problems.loaders import load_dimacs_graph

TRIANGLE_PLUS_ONE = "p edge 4 3\ne 1 2\ne 2 3\ne 1 3\n"


def _write_graph(tmp_path: pathlib.Path) -> pathlib.Path:
    gph = tmp_path / "g.gph"
    gph.write_text(TRIANGLE_PLUS_ONE)
    return gph


def _write_instance(tmp_path: pathlib.Path, gph: pathlib.Path, weights: pathlib.Path, extra: str = "") -> pathlib.Path:
    toml = tmp_path / "wtest.toml"
    toml.write_text(
        f'name = "wtest"\nproblem = "mwis"\nfile = "{gph}"\nweights = "{weights}"\nsolver = "highs"\n{extra}'
    )
    return toml


def test_weights_file_assigns_in_vertex_order(tmp_path):
    gph = _write_graph(tmp_path)
    wfile = tmp_path / "g.weights.txt"
    wfile.write_text("1.5\n2.0\n3.0\n10.0\n")
    graph = load_problem(_write_instance(tmp_path, gph, wfile)).build_graph()
    assert [graph.nodes[v]["weight"] for v in sorted(graph.nodes)] == [1.5, 2.0, 3.0, 10.0]


def test_weights_file_count_mismatch_is_rejected(tmp_path):
    gph = _write_graph(tmp_path)
    wfile = tmp_path / "g.weights.txt"
    wfile.write_text("1.0\n2.0\n")
    with pytest.raises(ValueError, match="2 values for a graph of 4 vertices"):
        load_problem(_write_instance(tmp_path, gph, wfile)).build_graph()


def test_weights_file_non_numeric_line_is_rejected(tmp_path):
    graph = load_dimacs_graph(_write_graph(tmp_path))
    wfile = tmp_path / "g.weights.txt"
    wfile.write_text("1.0\ntwo\n3.0\n4.0\n")
    with pytest.raises(ValueError, match="line 2"):
        assign_weights_from_file(graph, wfile)


def test_weights_file_non_positive_value_is_rejected(tmp_path):
    graph = load_dimacs_graph(_write_graph(tmp_path))
    wfile = tmp_path / "g.weights.txt"
    wfile.write_text("1.0\n-2.0\n3.0\n4.0\n")
    with pytest.raises(ValueError, match="finite positive"):
        assign_weights_from_file(graph, wfile)


def test_weights_and_weight_seed_together_are_rejected(tmp_path):
    gph = _write_graph(tmp_path)
    wfile = tmp_path / "g.weights.txt"
    wfile.write_text("1.0\n2.0\n3.0\n4.0\n")
    with pytest.raises(ValueError, match="give one"):
        load_problem(_write_instance(tmp_path, gph, wfile, extra="weight_seed = 3\n"))


def test_mwis_pipeline_reads_file_weights(tmp_path):
    # On a triangle plus an isolated vertex with weights 1.5, 2, 3, 10,
    # the maximum weight independent set is the isolated vertex plus the
    # heaviest triangle vertex: 10 + 3 = 13.
    gph = _write_graph(tmp_path)
    wfile = tmp_path / "g.weights.txt"
    wfile.write_text("1.5\n2.0\n3.0\n10.0\n")
    from qoregraph.graphs import total_node_weight
    from qoregraph.solvers.dispatch import solve_independent_set

    graph = load_problem(_write_instance(tmp_path, gph, wfile)).build_graph()
    solution = solve_independent_set(graph, "highs", seed=1)
    assert total_node_weight(graph, solution) == 13.0
