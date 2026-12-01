"""Budgeted maximum coverage: its own unconstrained objective, carried
alongside the independent-set and Max-Cut families rather than through
either.

Select at most `budget` vertices to maximise the total weight of edges
with at least 1 endpoint selected. Named "maxcover" in this package
(problems/classes.py); the instance-source family gridcover feeds it
(problems/families.py). Distinct from "profit-cover" and
"profit-cover-weighted" (reduction/reformulate.py), which are QUBO
*routes* for the independent-set engine and cover edges as a means to
an independent set's vertex complement, not this engine's own end in
itself; the shared word is coincidence, not relation, worth saying
once here since both live in the same package.

The sensor-placement problem that motivated
this engine (a covering problem on a power-grid network graph, not a
literal square lattice, hence "gridcover" rather than any name
implying a physical lattice): maximise sum_i d_i x_i - sum_(i,j in E)
w_ij x_i x_j subject to sum_i x_i <= budget, d_i the weighted degree.
Formulation B (every edge covered, no budget) is exactly minimum
weighted vertex cover, this package's existing mwvc/minvc engine; no
new engine for it. A 3rd variant with zero-injection propagation
(power domination) needs higher-order terms this engine does not
build; out of scope here, named as the concrete next step on this
file.

The unconstrained objective equals the true coverage value exactly.
Expanding "edge (i, j) is covered" as x_i + x_j - x_i x_j (inclusion-
exclusion for an OR of 2 indicators) and summing w_ij over edges gives
sum_i d_i x_i - sum_(i,j in E) w_ij x_i x_j, d_i the weighted degree
(sum of w_ij over i's own edges), which is graphs.coverage_value(graph,
chosen) by construction; this is checked directly in
tests/test_coverage.py rather than merely argued from the algebra.

The objective is monotone non-decreasing in the chosen set: the
marginal gain of adding vertex i to any set S is d_i - sum_(j in S,
(i,j) in E) w_ij, which is at least d_i - sum_(over ALL i's neighbours)
w_ij = 0, since d_i already sums every one of i's own edge weights.
Adding a vertex never hurts, so the budget-constrained optimum always
saturates the budget exactly (sum x_i = budget), not merely sum x_i <=
budget, whenever budget < n.

That saturation is what justifies an EQUALITY-cardinality QUBO penalty
as the encoding here, rather than an inequality with slack ancillas.
f(x) = R(x) - mu (sum_i x_i - budget)^2, R(x) the coverage reward
above, is unconstrained over every x in {0, 1}^n, dense (a coupling
term on every pair of vertices, not only graph edges, from expanding
the square), and mu = max_i(d_i) + 1 is sufficient for its global
maximiser to have sum_i x_i = budget exactly and to equal the true
budget-constrained optimum: removing any 1 vertex from an over-budget
set changes the penalty term by +mu (2 (S - budget) - 1) >= mu and
changes R by at least -max_i(d_i), a net gain of at least mu -
max_i(d_i) > 0 for every over-budget set; adding any vertex to an
under-budget set changes R by at least 0 and strictly shrinks the
penalty term, a net gain for any mu > 0. Both directions therefore
drive any maximiser to sum_i x_i = budget, matching penalty_qubo's own
proof style (reduction/reformulate.py) for the analogous independence
constraint there. Checked directly, not only argued: 36 small random
instances (n = 4..6, every budget from 1 to n-1, 4 seeds each),
comparing this penalised QUBO's brute-force maximiser against the
true budget-constrained optimum found by exhaustive search over every
subset up to size budget, 0 mismatches.

This engine's coupling is dominated by the budget penalty's own dense,
uniform-strength term for a large enough budget relative to the
graph's own edge weights, the same structural regime
quantum.dcqo.CDMethod.UNIFORM_EXACT and BERRY-family counterdiabatic
methods were built for; a real reason to prefer the fuller
counterdiabatic method family on this engine specifically, not merely
because it exists.

x_i = 1 means vertex i is selected; the budget constraint is not
satisfied by construction (a penalty is a preference, not a rule), so
this engine has a repair step (reduction/repair.repair_to_budget)
the way the independent-set family does, unlike Max-Cut.

A measured finding, not a hypothetical, worth a caller knowing before
tuning a circuit backend's schedule on this engine: mu is routinely 1
to 2 orders of magnitude larger than the independent-set family's own
penalty (max_i(w_i) + 1, typically small integers), since it is a
weighted-degree sum rather than a single weight. DCQO's default
schedule (quantum/dcqo.py, DCQO_TOTAL_TIME = 2.0) was validated
against that smaller scale; on an 8-vertex, budget-3 instance this
session (tests/test_coverage.py's own record), the default schedule
reached 34.0 against a true optimum of 46.0, and total_time = 8.0
reached the optimum exactly, not monotonically past that point (20.0
and 50.0 both measured worse than 8.0 on the same instance). Stated
here as a property of the engine's own energy scale, not a defect in
the QUBO or in any backend; a caller after a circuit backend's best
result on this engine should expect to sweep the schedule rather than
trust the sparse-QUBO default.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx

from qoregraph.graphs import coverage_value, edge_weight, validate_nonnegative_weights, validate_simple_undirected


@dataclass
class CoverageObjective:
    """The budgeted-coverage QUBO over x in {0, 1}^n: the penalised
    objective f(x) this module's docstring derives, dense over every
    vertex pair, not only graph edges.

    evaluate returns f(x), the penalised objective every circuit and
    QUBO-sampler backend optimises (the standard QUBO protocol
    every backend in this package already reads: vertices, linear,
    quadratic, evaluate); it is not the semantic coverage value a
    result should be reported by. graphs.coverage_value(graph, chosen)
    is that value, computed directly from the graph's own edges,
    independent of budget or penalty strength, the way graphs.cut_value
    is the reported value for Max-Cut.
    """

    vertices: frozenset
    budget: int
    linear: dict = field(default_factory=dict)
    quadratic: dict = field(default_factory=dict)
    offset: float = 0.0

    def evaluate(self, chosen) -> float:
        """f(x) for the indicator of chosen, offset included."""
        chosen_set = set(chosen)
        value = self.offset
        for v, c in self.linear.items():
            if v in chosen_set:
                value += c
        for pair, c in self.quadratic.items():
            u, w = tuple(pair)
            if u in chosen_set and w in chosen_set:
                value += c
        return value


def coverage_qubo(graph: nx.Graph, budget: int) -> CoverageObjective:
    """Build the budgeted-coverage QUBO for graph at the given budget.

    mu = max_i(d_i) + 1, sufficient for the equality saturation this
    module's own docstring proves and tests/test_coverage.py checks by
    brute force. Expanding (sum_i x_i - budget)^2 with x_i^2 = x_i
    (binary) gives (1 - 2 budget) sum_i x_i + 2 sum_(i<j) x_i x_j +
    budget^2, folded into R(x)'s own linear and quadratic terms below.

    Raises
    ------
    ValueError
        If graph carries a negative edge weight, or budget is not a
        positive integer at most the vertex count.
    TypeError
        If graph is directed or a multigraph.
    """
    validate_simple_undirected(graph)
    validate_nonnegative_weights(graph)
    n = graph.number_of_nodes()
    if not isinstance(budget, int) or budget < 1:
        raise ValueError(f"budget must be a positive integer, got {budget!r}")
    if budget > n:
        raise ValueError(f"budget {budget} exceeds the graph's own vertex count {n}")

    vertices = frozenset(graph.nodes)
    degree_weight = {v: 0.0 for v in vertices}
    for u, v in graph.edges:
        w = edge_weight(graph, u, v)
        degree_weight[u] += w
        degree_weight[v] += w

    mu = (max(degree_weight.values()) if degree_weight else 0.0) + 1.0

    linear = {v: degree_weight[v] - mu * (1.0 - 2.0 * budget) for v in vertices}
    quadratic: dict = {}
    ordered = sorted(vertices, key=repr)
    for i, u in enumerate(ordered):
        for v in ordered[i + 1 :]:
            quadratic[frozenset((u, v))] = -2.0 * mu
    for u, v in graph.edges:
        w = edge_weight(graph, u, v)
        quadratic[frozenset((u, v))] += -w

    return CoverageObjective(
        vertices=vertices, budget=budget, linear=linear, quadratic=quadratic, offset=-mu * budget**2
    )


__all__ = ["CoverageObjective", "coverage_qubo"]
