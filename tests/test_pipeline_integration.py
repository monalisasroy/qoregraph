"""End-to-end composition tests: reduce, reformulate, solve, repair, reconstruct.

Each stage is already cross-checked against an independent reference on
its own (test_reduce.py, test_reformulate.py, test_repair.py,
test_baselines.py); what has not yet been exercised is the full chain
composing correctly, in the pipeline's order: reduce
the full graph, reformulate the kernel, solve it, decode, repair to
feasibility, and reconstruct on the original graph. This module is that
chain, run 2 ways: once through HiGHS solving the kernel exactly, so the
whole chain should reproduce the exact answer on the original graph
exactly; and once through the profit route's raw optimum, which
reformulate.py already shows can be infeasible, so repair has to do
real work before reconstruction is valid.
"""

from __future__ import annotations

import itertools

import networkx as nx
import pytest

from qoregraph.solvers.baselines import highs_max_independent_set
from qoregraph.solvers.exact import exact_max_independent_set
from qoregraph.graphs import is_independent_set, is_maximal_independent_set, total_node_weight
from qoregraph.reduction.reduce import reconstruct_independent_set, reduce_independent_set
from qoregraph.reduction.reformulate import profit_cover_weighted_qubo
from qoregraph.reduction.repair import repair_to_independent_set


@pytest.mark.parametrize("seed", range(15))
def test_full_chain_via_highs_matches_exact_on_original(seed):
    """reduce -> HiGHS solves the kernel exactly -> reconstruct, compared
    against the exact engine run directly on the untouched original
    graph. No decode or repair step is needed on this path, because
    HiGHS already returns a feasible, optimal independent set of the
    kernel directly."""
    g = nx.erdos_renyi_graph(16, 0.25, seed=seed)
    exact_on_original = exact_max_independent_set(g)

    reduction = reduce_independent_set(g)
    kernel_solution = (
        highs_max_independent_set(reduction.kernel) if reduction.n_after_reduction > 0 else frozenset()
    )
    reconstructed = reconstruct_independent_set(kernel_solution, reduction)

    assert is_independent_set(g, reconstructed)
    assert is_maximal_independent_set(g, reconstructed)
    assert total_node_weight(g, reconstructed) == pytest.approx(exact_on_original.value)


@pytest.mark.parametrize("seed", range(10))
def test_full_chain_via_profit_route_needs_and_gets_repair(seed):
    """reduce -> reformulate the kernel by profit -> take the QUBO's own
    raw global optimum (brute force, since kernels here are small) ->
    decode -> repair -> reconstruct. The profit decode is not asserted
    independent going in; repair.py is what makes the final result
    feasible, and the test confirms the chain still reaches the exact
    weight on the original graph despite that detour.
    """
    g = nx.erdos_renyi_graph(13, 0.3, seed=seed)
    exact_on_original = exact_max_independent_set(g)
    reduction = reduce_independent_set(g)

    if reduction.n_after_reduction == 0:
        kernel_repaired: frozenset = frozenset()
    else:
        qubo = profit_cover_weighted_qubo(reduction.kernel)
        best_subset, best_value = frozenset(), qubo.evaluate(frozenset())
        kernel_nodes = list(reduction.kernel.nodes)
        for r in range(len(kernel_nodes) + 1):
            for combo in itertools.combinations(kernel_nodes, r):
                value = qubo.evaluate(combo)
                if value > best_value:
                    best_subset, best_value = frozenset(combo), value
        decoded = qubo.decode_independent_set(best_subset)
        kernel_repaired = repair_to_independent_set(reduction.kernel, decoded)

    reconstructed = reconstruct_independent_set(kernel_repaired, reduction)

    assert is_independent_set(g, reconstructed)
    assert is_maximal_independent_set(g, reconstructed)
    assert total_node_weight(g, reconstructed) == pytest.approx(exact_on_original.value)


def test_full_chain_on_a_fully_reduced_instance_needs_no_solver():
    """A path is fully resolved by kernelisation alone (test_reduce.py
    already shows this); the full chain should short-circuit to the
    exact answer with an empty kernel and no solver call at all, the
    'Solved and Bypassed' case."""
    g = nx.path_graph(10)
    exact_on_original = exact_max_independent_set(g)
    reduction = reduce_independent_set(g)
    assert reduction.n_after_reduction == 0  # the bypass case: nothing left to solve
    reconstructed = reconstruct_independent_set(frozenset(), reduction)
    assert is_independent_set(g, reconstructed)
    assert total_node_weight(g, reconstructed) == pytest.approx(exact_on_original.value)
