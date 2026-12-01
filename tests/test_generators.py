"""Structural cross-checks for the synthetic ensembles.

Each generator is checked against the one property that defines its
ensemble: every vertex of a d-regular graph has degree exactly d, and a
G(n, p) graph reproduces exactly under a repeated seed. Statistical
properties of G(n, p) beyond exact reproduction are not asserted here,
since a single-instance edge-count check at small n has too wide a
tolerance to catch a real defect.
"""

from __future__ import annotations

import pytest

from qoregraph.problems.generators import erdos_renyi, random_regular


def test_erdos_renyi_vertex_count():
    g = erdos_renyi(20, 0.3, seed=1)
    assert g.number_of_nodes() == 20


def test_erdos_renyi_reproducible_under_same_seed():
    g1 = erdos_renyi(30, 0.2, seed=42)
    g2 = erdos_renyi(30, 0.2, seed=42)
    assert set(g1.edges) == set(g2.edges)


def test_erdos_renyi_different_seeds_differ():
    g1 = erdos_renyi(50, 0.5, seed=1)
    g2 = erdos_renyi(50, 0.5, seed=2)
    assert set(g1.edges) != set(g2.edges)


def test_erdos_renyi_p_zero_is_empty():
    g = erdos_renyi(10, 0.0, seed=1)
    assert g.number_of_edges() == 0


def test_erdos_renyi_p_one_is_complete():
    g = erdos_renyi(8, 1.0, seed=1)
    assert g.number_of_edges() == 8 * 7 // 2


def test_erdos_renyi_rejects_bad_probability():
    with pytest.raises(ValueError):
        erdos_renyi(10, 1.5, seed=1)
    with pytest.raises(ValueError):
        erdos_renyi(10, -0.1, seed=1)


def test_erdos_renyi_rejects_bad_n():
    with pytest.raises(ValueError):
        erdos_renyi(0, 0.5, seed=1)


def test_random_regular_every_vertex_has_degree_d():
    g = random_regular(16, 3, seed=5)
    assert g.number_of_nodes() == 16
    assert all(degree == 3 for _, degree in g.degree)


def test_random_regular_reproducible_under_same_seed():
    g1 = random_regular(20, 4, seed=9)
    g2 = random_regular(20, 4, seed=9)
    assert set(g1.edges) == set(g2.edges)


def test_random_regular_rejects_odd_product():
    # n * d odd: no simple graph can have every vertex at degree d.
    with pytest.raises(ValueError):
        random_regular(5, 3, seed=1)  # 5 * 3 = 15, odd


def test_random_regular_rejects_degree_at_least_n():
    with pytest.raises(ValueError):
        random_regular(5, 5, seed=1)


def test_random_regular_rejects_negative_degree():
    with pytest.raises(ValueError):
        random_regular(5, -1, seed=1)


def test_generators_produce_unweighted_graphs():
    for g in (erdos_renyi(10, 0.4, seed=1), random_regular(10, 3, seed=1)):
        assert not any("weight" in data for _, data in g.nodes(data=True))
        assert not any("weight" in data for _, _, data in g.edges(data=True))
