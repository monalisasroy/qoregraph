"""Classical baselines: the greedy floor and the open exact solver.

Two solvers, standing in for the 2 ends of the classical baseline set. The minimum-degree greedy constructor is the
QOBLIB and Egger post-processing floor: repeatedly take the
lowest-current-degree vertex, which is the constructor a GNN or a
quantum sample has to beat to say anything. HiGHS, through
scipy.optimize.milp, is the open exact solver, so the exact bar this
package reports does not depend on a commercial licence; KaMIS or
ReduMIS and Gurobi are stronger baselines that the package does not
run; they are cited from the decathlon's
own recorded numbers rather than run here, an open point stated in
docs/notes.md rather than silently skipped.

HiGHS returns a maximum-weight independent set. The greedy constructors
return a maximal one, and there are 2 of them because a single ordering
rule cannot serve both the unweighted and the weighted objective:
greedy_independent_set orders by degree alone and is the published
unweighted floor, while greedy_weight_independent_set orders by
w(v) / (deg(v) + 1) and is the published weighted floor. The 2 agree
exactly on an unweighted instance, where the second rule reduces to the
first, and tests/test_baselines.py pins that reduction.

The same routing this package uses everywhere covers MINVC (the
complement) and MAXCL or MWCL (run on the complement graph) without a
second implementation.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from qoregraph.graphs import edge_weight, node_weight, validate_nonnegative_weights, validate_simple_undirected


def greedy_weight_independent_set(graph: nx.Graph) -> frozenset:
    """Weighted greedy independent set (GWMIN, Sakai, Togasaki, and
    Yamazaki, Discrete Appl. Math. 126, 313, 2003): the weighted floor.

    Repeatedly selects the remaining vertex of largest current
    w(v) / (deg(v) + 1), adds it, and removes it and its neighbours.
    The ratio is the vertex's own weight against the weight it can cost
    by exclusion, so a heavy vertex is taken even at high degree, which
    is the case the minimum-degree rule below cannot see: on a star
    whose centre carries the whole weight, degree order takes the leaves
    and this rule takes the centre.

    Reduces exactly to greedy_independent_set on an unweighted instance,
    where every w(v) is 1 and the largest 1 / (deg(v) + 1) is the
    smallest degree, with the same insertion-order tie-break.
    Always returns a feasible, maximal independent set.
    """
    remaining = graph.copy()
    result: set = set()
    order = {v: i for i, v in enumerate(graph.nodes)}
    while remaining.number_of_nodes() > 0:
        v = max(
            remaining.nodes,
            key=lambda x: (node_weight(remaining, x) / (remaining.degree(x) + 1), -order[x]),
        )
        result.add(v)
        neighbours = list(remaining.neighbors(v))
        remaining.remove_node(v)
        remaining.remove_nodes_from(neighbours)
    return frozenset(result)


def greedy_independent_set(graph: nx.Graph) -> frozenset:
    """Minimum-degree greedy independent set: the QOBLIB and Egger floor.

    Repeatedly selects the remaining vertex of smallest current degree
    (ties broken by insertion order), adds it, and removes it and its
    neighbours, so ties do not affect feasibility, only which
    equally-good vertex is chosen first. Reads no node weight, so on a
    weighted instance it is a maximal independent set rather than a
    weight-aware one; greedy_weight_independent_set above is the
    weighted constructor, and the 2 agree where every weight is equal.
    Always returns a feasible, maximal independent set.
    """
    remaining = graph.copy()
    result: set = set()
    while remaining.number_of_nodes() > 0:
        v = min(remaining.nodes, key=lambda x: remaining.degree(x))
        result.add(v)
        neighbours = list(remaining.neighbors(v))
        remaining.remove_node(v)
        remaining.remove_nodes_from(neighbours)
    return frozenset(result)


def highs_max_independent_set(graph: nx.Graph, budget: int | None = None) -> frozenset:
    """The exact maximum-weight independent set via HiGHS (scipy.optimize.milp).

    Binary program: maximise sum_i w_i x_i subject to x_i + x_j <= 1 for
    every edge (i, j). scipy.optimize.milp minimises, so the objective
    is negated; the result is exact, and is the open,
    licence-free exact bar this package reports against (Huangfu and
    Hall, Math. Prog. Comp. 10, 119, 2018).

    budget, when given, adds exactly 1 further row, sum_i x_i <=
    budget, and nothing else changes: still exact, still the same
    objective and the same edge constraints, now the true optimum of
    the cardinality-constrained problem rather than an approximation
    to it. Every other solver on this engine has no equivalent
    budget-aware route and is instead repaired to budget after solving
    the unconstrained problem (reduction.repair.
    repair_to_independent_set_with_budget); this parameter exists so
    highs specifically, the exact reference this package's every other
    certified-optimum table already means, stays exact under a budget
    too, rather than becoming the 1 exception that quietly means
    something weaker.

    Raises
    ------
    ValueError
        If graph carries a negative weight, budget is not a positive
        integer, or the solver does not report success (which a
        well-posed binary program should not produce; surfaced rather
        than silently returning an empty set).
    TypeError
        If graph is directed or a multigraph.
    """
    validate_simple_undirected(graph)
    validate_nonnegative_weights(graph)
    if budget is not None and budget < 1:
        raise ValueError(f"budget must be a positive integer, got {budget}")
    nodes = list(graph.nodes)
    n = len(nodes)
    if n == 0:
        return frozenset()
    index = {v: i for i, v in enumerate(nodes)}
    weights = np.array([node_weight(graph, v) for v in nodes], dtype=float)
    cost = -weights  # milp minimises; negate to maximise weight

    edges = list(graph.edges)
    if edges:
        rows = [np.zeros(n) for _ in edges]
        ubs = [1.0 for _ in edges]
        for row_vec, (u, v) in zip(rows, edges):
            row_vec[index[u]] = 1.0
            row_vec[index[v]] = 1.0
    else:
        rows = [np.zeros(n)]
        ubs = [1.0]
    if budget is not None:
        rows.append(np.ones(n))
        ubs.append(float(budget))
    constraints = LinearConstraint(np.array(rows), ub=np.array(ubs))

    bounds = Bounds(lb=0.0, ub=1.0)
    result = milp(cost, constraints=constraints, integrality=np.ones(n), bounds=bounds)
    if not result.success:
        raise ValueError(f"HiGHS MILP did not report success: {result.message}")
    chosen = result.x > 0.5
    return frozenset(nodes[i] for i in range(n) if chosen[i])


def highs_max_coverage(graph: nx.Graph, budget: int) -> frozenset:
    """The exact solution to budgeted maximum coverage via HiGHS
    (scipy.optimize.milp): select at most budget vertices maximising
    the weight of edges with at least 1 endpoint selected.

    Binary program in n + m variables (1 per vertex, 1 per edge): the
    vertex variables x_i are the coverage.CoverageObjective decision
    variables directly; the edge variables y_uv are the standard
    McCormick linearisation of x_u x_v, needed because milp accepts
    only linear constraints. y_uv <= x_u, y_uv <= x_v, and y_uv >=
    x_u + x_v - 1 pin y_uv to exactly x_u AND x_v at any integral
    solution (y_uv itself is left continuous in [0, 1], no integrality
    constraint on it, so the binary program has only n integer
    variables, not n + m); maximise sum_i d_i x_i - sum_(u,v) w_uv
    y_uv subject to sum_i x_i <= budget, d_i the weighted degree,
    exactly graphs.coverage_value's own objective (coverage.py's
    module docstring derives the equivalence). scipy.optimize.milp
    minimises, so the objective is negated. Verified against brute-
    force enumeration on 5 random 7-vertex instances before being
    trusted, exact match on
    every one.

    Raises
    ------
    ValueError
        If graph carries a negative edge weight, budget is not a
        positive integer, or the solver does not report success.
    TypeError
        If graph is directed or a multigraph.
    """
    validate_simple_undirected(graph)
    validate_nonnegative_weights(graph)
    if not isinstance(budget, int) or budget < 1:
        raise ValueError(f"budget must be a positive integer, got {budget!r}")
    nodes = list(graph.nodes)
    n = len(nodes)
    if n == 0:
        return frozenset()
    index = {v: i for i, v in enumerate(nodes)}
    edges = list(graph.edges)
    m = len(edges)
    num_vars = n + m

    degree_weight = {v: 0.0 for v in nodes}
    for u, v in edges:
        w = edge_weight(graph, u, v)
        degree_weight[u] += w
        degree_weight[v] += w

    cost = np.zeros(num_vars)
    for v in nodes:
        cost[index[v]] = -degree_weight[v]
    for k, (u, v) in enumerate(edges):
        cost[n + k] = edge_weight(graph, u, v)  # minimise +w * y, since maximising -w * y

    rows: list = []
    lb: list = []
    ub: list = []
    budget_row = np.zeros(num_vars)
    for v in nodes:
        budget_row[index[v]] = 1.0
    rows.append(budget_row)
    lb.append(-np.inf)
    ub.append(float(budget))
    for k, (u, v) in enumerate(edges):
        y = n + k
        r1 = np.zeros(num_vars)
        r1[y] = 1.0
        r1[index[u]] = -1.0
        rows.append(r1)
        lb.append(-np.inf)
        ub.append(0.0)
        r2 = np.zeros(num_vars)
        r2[y] = 1.0
        r2[index[v]] = -1.0
        rows.append(r2)
        lb.append(-np.inf)
        ub.append(0.0)
        r3 = np.zeros(num_vars)
        r3[y] = -1.0
        r3[index[u]] = 1.0
        r3[index[v]] = 1.0
        rows.append(r3)
        lb.append(-np.inf)
        ub.append(1.0)

    constraints = LinearConstraint(np.array(rows), lb=np.array(lb), ub=np.array(ub))
    bounds = Bounds(lb=0.0, ub=1.0)
    integrality = np.array([1] * n + [0] * m)
    result = milp(cost, constraints=constraints, integrality=integrality, bounds=bounds)
    if not result.success:
        raise ValueError(f"HiGHS MILP did not report success: {result.message}")
    chosen = result.x[:n] > 0.5
    return frozenset(nodes[i] for i in range(n) if chosen[i])


__all__ = [
    "greedy_independent_set",
    "greedy_weight_independent_set",
    "highs_max_coverage",
    "highs_max_independent_set",
]
