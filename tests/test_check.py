"""Tests for check_solution across every problem label, feasible and not."""

from __future__ import annotations

import networkx as nx
import pytest

from qoregraph.check import check_solution


def test_maxis_feasible_and_maximal():
    g = nx.path_graph(5)
    result = check_solution(g, "maxis", {0, 2, 4})
    assert result.feasible
    assert result.maximal


def test_maxis_feasible_but_not_maximal():
    g = nx.path_graph(5)
    result = check_solution(g, "maxis", {0})  # 2 and 4 could still be added
    assert result.feasible
    assert not result.maximal


def test_maxis_infeasible():
    g = nx.path_graph(5)
    result = check_solution(g, "maxis", {0, 1})
    assert not result.feasible
    assert result.maximal is False


def test_minvc_feasible():
    g = nx.path_graph(5)
    result = check_solution(g, "minvc", {1, 3})
    assert result.feasible
    assert result.maximal is None


def test_minvc_infeasible():
    g = nx.path_graph(5)
    result = check_solution(g, "minvc", {1})  # edge (3,4) uncovered
    assert not result.feasible


def test_maxcl_feasible():
    g = nx.complete_graph(4)
    result = check_solution(g, "maxcl", {0, 1, 2})
    assert result.feasible


def test_maxcl_infeasible():
    g = nx.path_graph(4)
    result = check_solution(g, "maxcl", {0, 1, 2})  # 0 and 2 not adjacent
    assert not result.feasible


def test_mwcl_uses_the_same_predicate_as_maxcl():
    g = nx.complete_graph(3)
    assert check_solution(g, "mwcl", {0, 1}).feasible
    assert check_solution(g, "mwis", {0}).feasible


def test_maxcut_every_side_is_feasible():
    g = nx.path_graph(4)
    assert check_solution(g, "maxcut", {0, 2}).feasible
    assert check_solution(g, "maxcut", set()).feasible
    assert check_solution(g, "maxcut", set(g.nodes)).feasible


def test_maxcut_rejects_a_vertex_outside_the_graph():
    g = nx.path_graph(4)
    result = check_solution(g, "maxcut", {0, 99})
    assert not result.feasible


def test_check_rejects_unknown_problem():
    g = nx.path_graph(3)
    with pytest.raises(ValueError):
        check_solution(g, "not_a_problem", {0})
