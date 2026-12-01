"""Tests for the DIMACS ascii graph loader, against hand-written files.

Every malformed-input branch gets its own tiny file, written to a pytest
tmp_path fixture, so the parser's error paths are exercised directly
rather than only its happy path.
"""

from __future__ import annotations

import pytest

from qoregraph.problems.loaders import load_dimacs_graph


def _write(tmp_path, name, content):
    path = tmp_path / name
    path.write_text(content)
    return path


def test_loads_a_small_valid_file(tmp_path):
    content = "c a triangle plus a pendant\np edge 4 4\ne 1 2\ne 2 3\ne 1 3\ne 3 4\n"
    path = _write(tmp_path, "small.clq", content)
    g = load_dimacs_graph(path)
    assert g.number_of_nodes() == 4
    assert set(g.nodes) == {0, 1, 2, 3}  # translated to 0-indexed
    assert set(g.edges) == {(0, 1), (1, 2), (0, 2), (2, 3)}


def test_comments_interleaved_with_edges(tmp_path):
    content = "c header\np edge 3 2\nc a comment between edges\ne 1 2\nc another\ne 2 3\n"
    path = _write(tmp_path, "interleaved.clq", content)
    g = load_dimacs_graph(path)
    assert g.number_of_nodes() == 3
    assert set(g.edges) == {(0, 1), (1, 2)}


def test_blank_lines_are_skipped(tmp_path):
    content = "p edge 2 1\n\ne 1 2\n\n"
    path = _write(tmp_path, "blank.clq", content)
    g = load_dimacs_graph(path)
    assert g.number_of_nodes() == 2
    assert set(g.edges) == {(0, 1)}


def test_isolated_vertices_beyond_the_edges_are_kept(tmp_path):
    content = "p edge 5 1\ne 1 2\n"
    path = _write(tmp_path, "isolated.clq", content)
    g = load_dimacs_graph(path)
    assert g.number_of_nodes() == 5  # vertices 3, 4, 5 (1-indexed) carry no edge


def test_rejects_missing_p_line(tmp_path):
    path = _write(tmp_path, "no_p.clq", "c just a comment, no p line and no edges\n")
    with pytest.raises(ValueError, match="no 'p edge"):
        load_dimacs_graph(path)


def test_rejects_edge_before_p_line(tmp_path):
    path = _write(tmp_path, "early_edge.clq", "e 1 2\np edge 2 1\n")
    with pytest.raises(ValueError, match="before the p line"):
        load_dimacs_graph(path)


def test_rejects_malformed_p_line(tmp_path):
    path = _write(tmp_path, "bad_p.clq", "p col 3 2\ne 1 2\n")
    with pytest.raises(ValueError, match="expected 'p edge"):
        load_dimacs_graph(path)


def test_rejects_edge_count_mismatch(tmp_path):
    path = _write(tmp_path, "mismatch.clq", "p edge 3 5\ne 1 2\ne 2 3\n")
    with pytest.raises(ValueError, match="declares 5 edges, file has 2"):
        load_dimacs_graph(path)


def test_rejects_out_of_range_vertex(tmp_path):
    path = _write(tmp_path, "oob.clq", "p edge 3 1\ne 1 9\n")
    with pytest.raises(ValueError, match="out of range"):
        load_dimacs_graph(path)


def test_rejects_malformed_edge_line(tmp_path):
    """5 tokens is malformed under both the unweighted (3-token) and
    weighted (4-token) forms; "e 1 2 3" is no longer a case of this,
    a real consequence of the weight extension,
    since that reads as a legitimate 4-token weighted edge now."""
    path = _write(tmp_path, "bad_e.clq", "p edge 3 1\ne 1 2 3 4\n")
    with pytest.raises(ValueError, match=r"expected 'e <u> <v>' or 'e <u> <v> <w>'"):
        load_dimacs_graph(path)


def test_rejects_non_integer_endpoint(tmp_path):
    path = _write(tmp_path, "non_int.clq", "p edge 3 1\ne 1 x\n")
    with pytest.raises(ValueError, match="non-integer endpoint"):
        load_dimacs_graph(path)


def test_rejects_unrecognised_line_type(tmp_path):
    path = _write(tmp_path, "unknown.clq", "p edge 2 1\nx 1 2\n")
    with pytest.raises(ValueError, match="unrecognised line type"):
        load_dimacs_graph(path)


# --- the optional edge-weight token ---


def test_a_3_token_edge_line_gets_the_default_weight():
    from qoregraph.graphs import DEFAULT_WEIGHT, edge_weight

    import pathlib
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "unweighted.gph"
        path.write_text("p edge 2 1\ne 1 2\n")
        graph = load_dimacs_graph(path)
    assert edge_weight(graph, 0, 1) == DEFAULT_WEIGHT


def test_a_4_token_edge_line_assigns_the_given_weight(tmp_path):
    from qoregraph.graphs import edge_weight

    path = _write(tmp_path, "weighted.gph", "p edge 2 1\ne 1 2 3.5\n")
    graph = load_dimacs_graph(path)
    assert edge_weight(graph, 0, 1) == 3.5


def test_weighted_and_unweighted_edge_lines_can_be_mixed(tmp_path):
    """Nothing in the format forbids this, stated directly in the
    function's own docstring; checked here rather than only claimed."""
    from qoregraph.graphs import DEFAULT_WEIGHT, edge_weight

    path = _write(tmp_path, "mixed.gph", "p edge 3 2\ne 1 2 5.0\ne 2 3\n")
    graph = load_dimacs_graph(path)
    assert edge_weight(graph, 0, 1) == 5.0
    assert edge_weight(graph, 1, 2) == DEFAULT_WEIGHT


def test_rejects_a_non_numeric_edge_weight(tmp_path):
    path = _write(tmp_path, "bad_weight.gph", "p edge 2 1\ne 1 2 heavy\n")
    with pytest.raises(ValueError, match="non-numeric edge weight"):
        load_dimacs_graph(path)


@pytest.mark.parametrize("bad_weight", ["0", "-1.0", "nan", "inf"])
def test_rejects_a_non_positive_or_non_finite_edge_weight(tmp_path, bad_weight):
    path = _write(tmp_path, "bad_weight.gph", f"p edge 2 1\ne 1 2 {bad_weight}\n")
    with pytest.raises(ValueError, match="finite positive number"):
        load_dimacs_graph(path)


def test_every_committed_gph_file_still_loads_with_only_default_weights():
    """The backward-compatibility claim of the weight extension,
    checked directly against the full committed instance set: every file
    written before the 4th-token weight extension existed must still
    come back at exactly graphs.DEFAULT_WEIGHT on every edge. The 2
    deliberately weighted gridcover instances added in the same
    session (gridnet_n16_mu3_s1_w.gph, gridnet_n24_mu5_s1_w.gph) are
    the 1 expected exception, named here explicitly rather than
    silently excluded, since the whole point of this test is that an
    exception should be visible, not swallowed."""
    import pathlib

    from qoregraph.graphs import DEFAULT_WEIGHT

    deliberately_weighted = {"gridnet_n16_mu3_s1_w.gph", "gridnet_n24_mu5_s1_w.gph"}
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    gph_files = sorted((repo_root / "problems").rglob("*.gph"))
    assert len(gph_files) >= 30  # a floor, not the exact count, so a future addition does not break this
    for path in gph_files:
        if path.name in deliberately_weighted:
            continue
        graph = load_dimacs_graph(path)
        weights = {data.get("weight", DEFAULT_WEIGHT) for _, _, data in graph.edges(data=True)}
        assert weights <= {DEFAULT_WEIGHT}, f"{path} carries an unexpected non-default weight: {weights}"
