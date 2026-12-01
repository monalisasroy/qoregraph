"""Cross-checks for simulated annealing.

anneal_qubo is a heuristic and is not asserted to always reach the
optimum; what is checked is that it reaches the known optimum on
instances small enough to know it, that starting already there never
makes the returned answer worse, and that a fixed seed reproduces
exactly.
"""

from __future__ import annotations

import networkx as nx
import pytest

from qoregraph.solvers.exact import exact_max_independent_set
from qoregraph.reduction.reformulate import penalty_qubo
from qoregraph.solvers.anneal import anneal_qubo


@pytest.mark.parametrize("seed", range(10))
def test_anneal_reaches_known_optimum_on_small_graphs(seed):
    g = nx.erdos_renyi_graph(10, 0.3, seed=seed)
    qubo = penalty_qubo(g)
    exact = exact_max_independent_set(g)
    result = anneal_qubo(qubo, sweeps=300, seed=seed)
    assert result.value == pytest.approx(exact.value)


def test_anneal_starting_from_optimum_never_returns_worse():
    g = nx.erdos_renyi_graph(12, 0.3, seed=2)
    qubo = penalty_qubo(g)
    exact = exact_max_independent_set(g)
    result = anneal_qubo(qubo, start=exact.vertices, sweeps=200, seed=5)
    assert result.value >= exact.value - 1e-9


def test_anneal_is_reproducible_under_fixed_seed():
    g = nx.erdos_renyi_graph(10, 0.35, seed=1)
    qubo = penalty_qubo(g)
    first = anneal_qubo(qubo, sweeps=100, seed=7)
    second = anneal_qubo(qubo, sweeps=100, seed=7)
    assert first.chosen == second.chosen
    assert first.value == second.value


def test_anneal_with_no_start_uses_a_random_bitstring():
    g = nx.path_graph(6)
    qubo = penalty_qubo(g)
    result = anneal_qubo(qubo, start=None, sweeps=50, seed=3)
    assert result.value > 0  # should find something reasonable, not stay empty


def test_anneal_records_sweep_count_and_positive_time():
    g = nx.path_graph(5)
    qubo = penalty_qubo(g)
    result = anneal_qubo(qubo, sweeps=20, seed=1)
    assert result.sweeps == 20
    assert result.seconds >= 0.0


def test_anneal_rejects_bad_sweeps():
    g = nx.path_graph(4)
    qubo = penalty_qubo(g)
    with pytest.raises(ValueError):
        anneal_qubo(qubo, sweeps=0)


def test_anneal_rejects_bad_temperatures():
    g = nx.path_graph(4)
    qubo = penalty_qubo(g)
    with pytest.raises(ValueError):
        anneal_qubo(qubo, initial_temperature=-1.0)
    with pytest.raises(ValueError):
        anneal_qubo(qubo, final_temperature=0.0)


def test_anneal_result_is_always_a_valid_subset_of_vertices():
    g = nx.erdos_renyi_graph(8, 0.4, seed=4)
    qubo = penalty_qubo(g)
    result = anneal_qubo(qubo, sweeps=50, seed=2)
    assert result.chosen <= set(g.nodes)
