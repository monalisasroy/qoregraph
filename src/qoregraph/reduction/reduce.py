"""Classical kernelisation of the independent-set family, to a fixpoint.

Every problem in the family this package solves, MAXIS, MWIS, MINVC,
MAXCL, and MWCL, routes through one engine: maximum-weight independent
set. MINVC reads off as the vertex complement of the independent set
(Vertex-cover and independent-set membership partition every vertex, so
minimising a cover's weight is maximising the complementary set's
weight against the same total); MAXCL and MWCL run this same engine on
the complement graph, where a clique of the original graph is exactly an
independent set of the complement. This module is the reduce stage for
that one engine: it removes vertices whose independent-set membership is
already forced, to a fixpoint, leaving an irreducible kernel that the
solve stage is invoked on. The reduction fraction, 1 minus the kernel
size over the original size, is the number that keeps the pipeline
, because it states how much of the instance a solver never had to
touch.

Six rules are applied, until none fires:

- Domination inclusion: a vertex v with w(v) at least the total weight
 of its neighbours is in some maximum-weight independent set. Proof:
 take any maximum-weight independent set S not containing v; S's
 overlap with N(v) weighs at most the neighbour total, which w(v)
 already meets, so S' = (S minus N(v)) union {v} is independent and
 weighs at least as much as S, hence is also maximum, and contains v.
 This holds for the fully general weighted case, with no restriction,
 and subsumes both the isolated-vertex case (0 neighbours) and the
 unweighted pendant case (1 neighbour of equal weight) as special
 cases, so neither is a separate rule here. Identified in a parallel
 session's independent build of this same specification (reducerepair,
 19 July 2026) as "weighted domination inclusion"; re-derived from
 scratch above rather than taken on trust, and independently
 re-implemented and brute-force cross-checked against 300 random
 weighted graphs before being adopted, 300 of 300 exact.
- Neighbourhood dominance: for adjacent vertices u and v with N[u]
 contained in N[v] and w(u) at least w(v), v is removed, as it lies
 outside some maximum-weight independent set. Proof: take any
 independent set S containing v. Then u is not in S, and every
 neighbour of u other than v lies in N(v), so it is excluded by v's
 membership of S; hence S' = (S minus v) union {u} is independent and
 w(S') >= w(S). Each removal keeps at least one optimum, so the fixpoint
 does too. Weight-safe for any non-negative weighting; on an unweighted
 graph it is the classical domination rule. Exact twins of equal weight
 keep the vertex with the smaller label, so the kernel is deterministic.
 Measured on the Mosetti wind-farm ladder on 10 August 2026 (70 to 75
 per cent of every rung removed, the optimum preserved on all 12
 instances), and checked again by brute force before being added here.
- Degree-2 folding, non-adjacent neighbours: a vertex of degree 2 with
 non-adjacent neighbours is replaced by one synthetic vertex carrying
 their combined external neighbourhood, exactly reproducing alpha(G) =
 alpha(G') + 1 (full proof in docs/algorithm.md); a cardinality
 argument, restricted to unweighted graphs, since the weighted case
 would need a real weight comparison the package does not derive.
- Degree-2 triangle inclusion: a degree-2 vertex whose 2 neighbours are
 adjacent to each other is in some maximum independent set, because an
 independent set holds at most 1 of the 3 triangle vertices, and this
 one, uniquely among the 3, touches nothing outside it. Proof: let S be
 maximum; if S already contains v, done; if S contains exactly 1 of
 {u, w} (say u), then S' = (S minus u) union {v} is independent (v's
 only neighbours, u and w, are both excluded: u by construction, w
 because S was independent and contained u, adjacent to w) and the
 same size, so also maximum; if S contains neither, v can be added
 freely, contradicting S being maximum unless S already contained v.
 Cardinality argument, unweighted only, for the same reason as the
 fold rule. Same provenance as the domination rule: identified in
 reducerepair, re-derived and independently re-verified here (300 of
 300 random graphs) before being adopted.
- LP-relaxation persistency (Nemhauser and Trotter, Mathematical
 Programming 8(1), 232-248, 1975): the LP relaxation of the weighted
 vertex-cover program has an optimal half-integral solution, and any
 vertex fixed at 0 or 1 in it stays fixed in some optimal integer
 solution. Proved for the weighted case in the cited source, so it
 applies regardless of whether the instance carries node weight.
- High-degree inclusion: given any valid upper bound b on the current
 kernel's own minimum-vertex-cover size (here, the vertex count minus
 a maximal independent set found by greedy_independent_set, itself
 always a valid, if not necessarily tight, cover-size upper bound),
 every vertex of degree greater than b is in every minimum vertex
 cover, hence excluded from every maximum independent set. Proof,
 re-derived here rather than taken on trust: if some minimum cover C
 excluded such a vertex u, every one of u's deg(u) neighbours would
 have to be in C to cover u's edges, so |C| >= deg(u) > b >= |C|
 (since C is minimum and b is a valid upper bound), a contradiction.
 Removing u this way then licenses decrementing the budget by exactly
 1 for what remains: if C is a minimum cover of the current graph
 containing u (shown above to be forced), C minus {u} is a valid
 cover of the graph with u removed, of size |C| - 1 <= b - 1, so
 b - 1 remains a valid upper bound for the residual graph, and the
 rule may be applied again. This is the classical kernelisation
 argument for vertex cover (Buss and Goldsmith, SIAM Journal on
 Computing 22(3), 1993, 560-572); the specific choice of a greedy
 independent-set complement as the upper bound, rather than a fixed
 decision-problem budget k, follows Angara et al. (arXiv:2604.25162,
 Section III.C, [HDR]), the paper this package was compared against
 when this rule was added. A cardinality argument over vertex count,
 restricted to unweighted graphs for the same reason as the 2 degree-2
 rules: the budget b is a count of vertices, not a weight total, and
 does not carry over to a weighted objective without a different
 argument the package does not derive.

Every rule is cross-checked in the test suite against the exact
reference engine on small random graphs, not trusted from the
derivation alone.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field

import networkx as nx
from scipy.optimize import linprog

from qoregraph.solvers.baselines import greedy_independent_set
from qoregraph.graphs import DEFAULT_WEIGHT, is_weighted, node_weight

HALF_INTEGER_TOLERANCE = 1e-7


@dataclass(frozen=True)
class FoldRecord:
    """One degree-2 fold: merged_vertex expands to pair if chosen, else to center."""

    merged_vertex: object
    center: object
    pair: tuple


@dataclass
class KernelisationResult:
    """The outcome of reducing one graph to its irreducible kernel.

    safe_set holds every vertex directly determined to belong to a
    maximum-weight independent set, whether an original vertex or a
    synthetic fold vertex later resolved by a further rule; folds holds
    every degree-2 fold applied, in application order, so reconstruction
    can undo them in reverse.
    """

    kernel: nx.Graph
    safe_set: set = field(default_factory=set)
    folds: list = field(default_factory=list)
    n_before_reduction: int = 0

    @property
    def n_after_reduction(self) -> int:
        return self.kernel.number_of_nodes()

    @property
    def fraction_removed(self) -> float:
        """1 minus the kernel size over the original size; 0 for an empty graph."""
        if self.n_before_reduction == 0:
            return 0.0
        return 1.0 - (self.n_after_reduction / self.n_before_reduction)


def _fresh_fold_label(counter: itertools.count) -> tuple:
    return ("__fold__", next(counter))


def _apply_domination_rule(graph: nx.Graph, safe_set: set) -> bool:
    """Move every vertex whose weight dominates its neighbourhood's total
    weight into safe_set, remove its closed neighbourhood, and return
    whether any fired.

    Subsumes isolated (0 neighbours, weight total 0) and, for an
    unweighted graph, pendant (1 neighbour of equal weight) as special
    cases, so neither is a separate rule. Weight-safe for any
    non-negative weighting, not restricted to the unweighted case.
    """
    fired = False
    changed = True
    while changed:
        changed = False
        for v in list(graph.nodes):
            if v not in graph:
                continue
            neighbours = list(graph.neighbors(v))
            neighbour_weight = sum(node_weight(graph, u) for u in neighbours)
            if node_weight(graph, v) >= neighbour_weight - 1e-9:
                safe_set.add(v)
                for u in neighbours:
                    if u in graph:
                        graph.remove_node(u)
                graph.remove_node(v)
                fired = True
                changed = True
    return fired


def _apply_neighbourhood_dominance_rule(graph: nx.Graph) -> bool:
    """Remove every vertex v dominated by a neighbour u (N[u] inside N[v],
    w(u) >= w(v)), to a fixpoint, and return whether any was removed.

    A removal changes the closed neighbourhoods only within distance 2 of
    the removed vertex, so only those vertices are checked again; the
    queue is ordered by repr, so the kernel does not depend on insertion
    order.
    """
    queue = [(repr(v), v) for v in graph.nodes]
    heapq.heapify(queue)
    queued = {v for _, v in queue}
    fired = False
    while queue:
        _, v = heapq.heappop(queue)
        queued.discard(v)
        if v not in graph:
            continue
        closed_v = set(graph.neighbors(v)) | {v}
        weight_v = node_weight(graph, v)
        for u in sorted(graph.neighbors(v), key=repr):
            weight_u = node_weight(graph, u)
            if weight_u < weight_v:
                continue
            closed_u = set(graph.neighbors(u)) | {u}
            if not closed_u <= closed_v:
                continue
            if closed_u == closed_v and weight_u == weight_v and repr(u) > repr(v):
                continue
            affected = set()
            for x in graph.neighbors(v):
                affected.add(x)
                affected.update(graph.neighbors(x))
            graph.remove_node(v)
            affected.discard(v)
            for x in affected:
                if x not in queued:
                    heapq.heappush(queue, (repr(x), x))
                    queued.add(x)
            fired = True
            break
    return fired


def _apply_degree2_fold_rule(graph: nx.Graph, folds: list, counter: itertools.count) -> bool:
    """Fold every degree-2 vertex whose 2 neighbours are non-adjacent.

    Restricted to the caller checking the graph is unweighted, for the
    reason stated in the module docstring. A degree-2 vertex whose
    neighbours ARE adjacent (a triangle) is not this rule's case; see
    _apply_triangle_inclusion_rule.
    """
    fired = False
    changed = True
    while changed:
        changed = False
        for v in list(graph.nodes):
            if v not in graph or graph.degree(v) != 2:
                continue
            u, w = tuple(graph.neighbors(v))
            if graph.has_edge(u, w):
                continue  # a triangle here is the other rule's case
            external = (set(graph.neighbors(u)) | set(graph.neighbors(w))) - {v, u, w}
            merged = _fresh_fold_label(counter)
            graph.add_node(merged)
            for x in external:
                graph.add_edge(merged, x)
            graph.remove_node(v)
            graph.remove_node(u)
            graph.remove_node(w)
            folds.append(FoldRecord(merged_vertex=merged, center=v, pair=(u, w)))
            fired = True
            changed = True
    return fired


def _apply_triangle_inclusion_rule(graph: nx.Graph, safe_set: set) -> bool:
    """Move every degree-2 vertex whose 2 neighbours are adjacent (a
    triangle) into safe_set, remove the closed neighbourhood, and
    return whether any fired.

    Restricted to unweighted graphs, for the same reason as the fold
    rule (a cardinality argument; see the module docstring for the
    proof).
    """
    fired = False
    changed = True
    while changed:
        changed = False
        for v in list(graph.nodes):
            if v not in graph or graph.degree(v) != 2:
                continue
            u, w = tuple(graph.neighbors(v))
            if not graph.has_edge(u, w):
                continue  # non-adjacent neighbours is the fold rule's case
            safe_set.add(v)
            graph.remove_node(u)
            graph.remove_node(w)
            graph.remove_node(v)
            fired = True
            changed = True
    return fired


def _lp_relaxation_rule(graph: nx.Graph, safe_set: set) -> bool:
    """Fix every vertex the Nemhauser-Trotter half-integral LP solution
    sets to exactly 0 or 1, remove it, and return whether any fired.

    x_v = 0 in the vertex-cover LP means v is safe in the independent
    set (added to safe_set); x_v = 1 means v is safe out of it (removed
    with no addition to safe_set); x_v = 0.5 leaves v in the kernel,
    unresolved by this rule.
    """
    nodes = list(graph.nodes)
    if not nodes or graph.number_of_edges() == 0:
        return False
    index = {v: i for i, v in enumerate(nodes)}
    n = len(nodes)
    cost = [node_weight(graph, v) for v in nodes]
    edges = list(graph.edges)
    a_ub = []
    b_ub = []
    for u, v in edges:
        row = [0.0] * n
        row[index[u]] = -1.0
        row[index[v]] = -1.0
        a_ub.append(row)
        b_ub.append(-1.0)
    result = linprog(cost, A_ub=a_ub, b_ub=b_ub, bounds=(0.0, 1.0), method="highs")
    if not result.success:
        raise RuntimeError(f"LP relaxation failed to solve: {result.message}")
    fired = False
    for v in nodes:
        x = result.x[index[v]]
        if x < HALF_INTEGER_TOLERANCE:
            safe_set.add(v)
            graph.remove_node(v)
            fired = True
        elif x > 1.0 - HALF_INTEGER_TOLERANCE:
            graph.remove_node(v)
            fired = True
        elif abs(x - 0.5) > HALF_INTEGER_TOLERANCE:
            raise RuntimeError(
                f"Nemhauser-Trotter LP returned a non-half-integral value "
                f"{x} at vertex {v!r}; expected 0, 0.5, or 1 within tolerance "
                f"{HALF_INTEGER_TOLERANCE}"
            )
    return fired


def _apply_high_degree_rule(graph: nx.Graph) -> bool:
    """Force every vertex whose degree exceeds a freshly computed vertex-
    cover upper bound out of the independent set (deleted with no
    addition to safe_set, exactly like the LP rule's x=1 case), and
    return whether any fired.

    The upper bound is recomputed fresh, from this call's own graph,
    each time this function runs: b = |V(graph)| - |greedy_independent_
    set(graph)|, always a valid (though not necessarily tight) vertex-
    cover size, since the complement of any independent set is a
    vertex cover. Each removal licenses decrementing b by 1 for the
    remainder of this call (see the module docstring for the proof);
    recomputing fresh via greedy on the next call, rather than carrying
    a running budget across the other rules in reduce_independent_set's
    own fixpoint loop, keeps each call self-contained and independently
    correct, at the cost of being less than continuously
    tightening the bound as the other rules also shrink the graph.
    """
    if graph.number_of_nodes() == 0:
        return False
    budget = graph.number_of_nodes() - len(greedy_independent_set(graph))
    fired = False
    progressed = True
    while progressed:
        progressed = False
        for v in list(graph.nodes):
            if v not in graph:
                continue
            if graph.degree(v) > budget:
                graph.remove_node(v)
                budget -= 1
                fired = True
                progressed = True
                break  # degrees changed; rescan from the current graph
    return fired


def reduce_independent_set(graph: nx.Graph) -> KernelisationResult:
    """Reduce graph to its irreducible kernel for maximum-weight independent set.

    Applies the domination, neighbourhood-dominance and LP-relaxation
    rules always (each is weight-safe for any non-negative weighting), and the degree-2 fold,
    triangle-inclusion, and high-degree rules only while the graph
    carries no node weight, in sequence, until no rule fires. The input
    graph is not mutated; the kernel is a working copy.
    """
    kernel = graph.copy()
    n_before_reduction = kernel.number_of_nodes()
    safe_set: set = set()
    folds: list = []
    counter = itertools.count()

    changed = True
    while changed:
        changed = False
        if _apply_domination_rule(kernel, safe_set):
            changed = True
        if _apply_neighbourhood_dominance_rule(kernel):
            changed = True
        if not is_weighted(kernel, "node"):
            if _apply_degree2_fold_rule(kernel, folds, counter):
                changed = True
            if _apply_triangle_inclusion_rule(kernel, safe_set):
                changed = True
            if _apply_high_degree_rule(kernel):
                changed = True
        if _lp_relaxation_rule(kernel, safe_set):
            changed = True

    return KernelisationResult(kernel=kernel, safe_set=safe_set, folds=folds, n_before_reduction=n_before_reduction)


def reconstruct_independent_set(kernel_solution, result: KernelisationResult) -> frozenset:
    """Expand an independent set chosen on the kernel back to the original graph.

    Processes folds in reverse of application order, so a fold created
    from an already-folded vertex is undone before the fold that created
    that vertex, which is the case a chained reduction produces.
    """
    chosen = set(kernel_solution) | set(result.safe_set)
    for fold in reversed(result.folds):
        if fold.merged_vertex in chosen:
            chosen.discard(fold.merged_vertex)
            chosen.update(fold.pair)
        else:
            chosen.add(fold.center)
    return frozenset(chosen)


__all__ = [
    "DEFAULT_WEIGHT",
    "FoldRecord",
    "HALF_INTEGER_TOLERANCE",
    "KernelisationResult",
    "reconstruct_independent_set",
    "reduce_independent_set",
]
