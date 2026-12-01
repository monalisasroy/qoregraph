"""Reformulate maximum-weight independent set as an unconstrained QUBO.

Three routes are implemented, all maximised over x in {0, 1}^n. Which
route a problem uses is a fact of the problem, declared once in
qoregraph.problems.classes and read from there by the pipeline, the
instance loader, and the reformulation-gap command; a caller names a
route only to override the declared default.

Penalty QUBO (Lucas, Front. Phys. 2, 5, 2014). f(x) = sum_i w_i x_i
minus lambda sum_(i,j in E) x_i x_j, x_i = 1 meaning vertex i is in the
independent set directly, no further decoding needed. lambda is set to
max_i(w_i) + 1, and penalty_qubo's docstring carries the argument that
this value is sufficient.

Profit cover (the MAXIMUM PROFIT COVER of Stege, van Rooij, Hertel, and
Hertel 2002, applied to MINVC, MAXIS, and MAXCL with QAOA by Angara,
Lykov, Stege, Alexeev, and Muller, arXiv:2503.10077). The objective is
c times the number of covered edges minus the size of the chosen set,
x_i = 1 meaning vertex i is in a candidate cover, so an independent set
is read off as the vertex complement. Expanding "edge (i, j) is
covered" as x_i + x_j - x_i x_j and summing over edges gives linear
coefficient c deg(i) - w_i and quadratic coefficient -c on every edge.

The 2 profit routes differ only in c. profit_cover_qubo is the
published form at c = 1, which counts vertices rather than weight and
is therefore offered only where every weight is 1; it refuses a
weighted instance rather than running outside the case it is proved
for. profit_cover_weighted_qubo sets c = max_i(w_i) + 1, which carries
the same twin to node weights, and its docstring gives both the
argument and the counterexample that c = 1 fails on.

Both mechanisms need 1 scalar derived from the instance, satisfying the
same shape of inequality: lambda above the largest gain from violating
the constraint, c above the largest cost of covering. Setting both by
the same rule is what makes a measured difference between the routes a
difference of encoding rather than of scale.

Coverage is rewarded rather than constrained, so a sampler's raw output
is decoded and repaired to feasibility (repair.py),
the same as for the penalty route.

Every route hands back a QUBO: linear and quadratic coefficients, an
evaluator, and a decode_independent_set method carrying the one
difference between them, so a caller never has to remember which route
is currently selected.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx

from qoregraph.graphs import node_weight, validate_nonnegative_weights, validate_simple_undirected

PENALTY_ROUTE = "penalty"
PROFIT_COVER_ROUTE = "profit-cover"
PROFIT_COVER_WEIGHTED_ROUTE = "profit-cover-weighted"
ROUTES = (PENALTY_ROUTE, PROFIT_COVER_ROUTE, PROFIT_COVER_WEIGHTED_ROUTE)
COVER_ROUTES = (PROFIT_COVER_ROUTE, PROFIT_COVER_WEIGHTED_ROUTE)


@dataclass
class QUBO:
    """An unconstrained quadratic objective over a fixed vertex set, to maximise.

    linear maps a vertex to its coefficient; quadratic maps a frozenset
    of exactly 2 distinct vertices to its coefficient.
    decode_independent_set is route-specific and is the only place the
    penalty and cover distinction surfaces to a caller.
    """

    vertices: frozenset
    linear: dict = field(default_factory=dict)
    quadratic: dict = field(default_factory=dict)
    route: str = PENALTY_ROUTE
    offset: float = 0.0

    def evaluate(self, chosen) -> float:
        """f(x) for the indicator of chosen; chosen need not be feasible for
        anything, since this objective has no feasibility constraint of its
        own."""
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

    def decode_independent_set(self, chosen) -> frozenset:
        """The independent-set reading of a chosen bitstring.

        Identity for the penalty route, since x already indicates
        independent-set membership; the vertex complement for either
        cover route, since x there indicates candidate-cover
        membership. No branch asserts the result is independent;
        repair.py is what makes that guarantee.
        """
        chosen_set = set(chosen)
        if self.route == PENALTY_ROUTE:
            return frozenset(chosen_set)
        if self.route in COVER_ROUTES:
            return frozenset(self.vertices - chosen_set)
        raise ValueError(f"unknown route {self.route!r}")  # pragma: no cover (constructors validate)


def penalty_qubo(graph: nx.Graph) -> QUBO:
    """The penalty-QUBO reformulation, lambda = max_i(w_i) + 1.

    This lambda is sufficient for the maximiser of f to be exactly the
    maximum-weight independent set. Flipping the lighter endpoint of any
    violated edge to 0 changes f by lambda times that vertex's
    violated-edge count minus its own weight, which is positive whenever
    lambda exceeds every weight, so no maximiser contains a violated
    edge; among independent sets f is the set's weight exactly.

    Raises
    ------
    ValueError
        If graph carries a negative weight.
    TypeError
        If graph is directed or a multigraph.
    """
    validate_simple_undirected(graph)
    validate_nonnegative_weights(graph)
    vertices = frozenset(graph.nodes)
    weights = {v: node_weight(graph, v) for v in vertices}
    penalty = (max(weights.values()) if weights else 0.0) + 1.0
    linear = dict(weights)
    quadratic = {frozenset((u, v)): -penalty for u, v in graph.edges}
    return QUBO(vertices=vertices, linear=linear, quadratic=quadratic, route=PENALTY_ROUTE)


def profit_cover_qubo(graph: nx.Graph) -> QUBO:
    """MAXIMUM PROFIT COVER at coverage reward c = 1, the published form.

    p(V') = |E(V')| - |V'|, where E(V') is the set of edges incident to
    V'. This is the objective Angara et al. state and solve, and its
    vertex term counts vertices rather than weight.

    Defined for the unweighted problem only, and the package refuses a
    weighted instance rather than running the formula outside the case
    it is proved for. With a weight above 1, dropping that vertex from
    a cover raises p, so the maximiser stops being a cover and its
    complement is not an independent set at all. Take
    profit_cover_weighted_qubo instead, whose coverage reward carries
    the same twin to node weights.

    Raises
    ------
    ValueError
        If graph carries any weight other than 1, or a negative weight.
    TypeError
        If graph is directed or a multigraph.
    """
    validate_simple_undirected(graph)
    validate_nonnegative_weights(graph)
    offending = sorted(str(v) for v in graph.nodes if node_weight(graph, v) != 1.0)
    if offending:
        raise ValueError(
            f"{PROFIT_COVER_ROUTE} is the unweighted Maximum Profit Cover and its vertex term "
            f"counts vertices, not weight; vertices {offending[:5]} carry a weight other than 1. "
            f"Use route {PROFIT_COVER_WEIGHTED_ROUTE!r}"
        )
    vertices = frozenset(graph.nodes)
    linear = {v: float(graph.degree(v)) - 1.0 for v in vertices}
    quadratic = {frozenset((u, v)): -1.0 for u, v in graph.edges}
    return QUBO(vertices=vertices, linear=linear, quadratic=quadratic, route=PROFIT_COVER_ROUTE)


def profit_cover_weighted_qubo(graph: nx.Graph) -> QUBO:
    """MAXIMUM PROFIT COVER carried to node weights, c = max_i(w_i) + 1.

    The objective is c times the covered-edge count minus the chosen
    weight, giving linear coefficient c deg(i) - w_i and quadratic
    coefficient -c on every edge.

    Why c is not 1. Take any x whose chosen set is not a cover, so some
    edge (u, v) is uncovered. Adding u covers at least that edge, for a
    change of at least c - w_u, which is positive for every vertex once
    c exceeds every weight, so no maximiser leaves an edge uncovered.
    Among covers the objective is c|E| minus the cover's weight, whose
    maximiser is the minimum-weight cover, the vertex complement of the
    maximum-weight independent set. At c = 1 that difference is 1 - w_u,
    which is 0 on an unweighted instance (a tie, so a partial cover can
    share the maximum) and negative wherever a weight exceeds 1 (so the
    maximiser drops heavy vertices): the 3-vertex path with weights 1,
    9, 4 is the smallest case, and tests/test_reformulate.py pins both
    it and the property this reward restores.

    Any c strictly above max_i(w_i) works. The package uses
    max_i(w_i) + 1, the rule penalty_qubo already uses for lambda, so
    the routes derive their scalar identically.

    Raises
    ------
    ValueError
        If graph carries a negative weight.
    TypeError
        If graph is directed or a multigraph.
    """
    validate_simple_undirected(graph)
    validate_nonnegative_weights(graph)
    vertices = frozenset(graph.nodes)
    weights = {v: node_weight(graph, v) for v in vertices}
    reward = (max(weights.values()) if weights else 0.0) + 1.0
    linear = {v: reward * graph.degree(v) - weights[v] for v in vertices}
    quadratic = {frozenset((u, v)): -reward for u, v in graph.edges}
    return QUBO(
        vertices=vertices, linear=linear, quadratic=quadratic, route=PROFIT_COVER_WEIGHTED_ROUTE
    )


_BUILDERS = {
    PENALTY_ROUTE: penalty_qubo,
    PROFIT_COVER_ROUTE: profit_cover_qubo,
    PROFIT_COVER_WEIGHTED_ROUTE: profit_cover_weighted_qubo,
}


def reformulate(graph: nx.Graph, route: str) -> QUBO:
    """Build the QUBO for a named route.

    The route a problem uses by default is declared in
    qoregraph.problems.classes and resolved before this function is
    called, so a name reaching here has already been validated against
    the problem that asked for it.

    Raises
    ------
    ValueError
        If route is not one of ROUTES, naming the allowed set.
    """
    try:
        builder = _BUILDERS[route]
    except KeyError:
        raise ValueError(f"reformulation route must be one of {ROUTES}, got {route!r}") from None
    return builder(graph)


__all__ = [
    "COVER_ROUTES",
    "PENALTY_ROUTE",
    "PROFIT_COVER_ROUTE",
    "PROFIT_COVER_WEIGHTED_ROUTE",
    "QUBO",
    "ROUTES",
    "penalty_qubo",
    "profit_cover_qubo",
    "profit_cover_weighted_qubo",
    "reformulate",
]
