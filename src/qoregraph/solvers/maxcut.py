"""Max-Cut: its own unconstrained objective, carried alongside the
independent-set family rather than through it.

Max-Cut does not enter the reduce stage. The kernelisation rules in
reduce.py come from parameterised vertex-cover complexity and have no
Max-Cut analogue in the package; a vertex of degree 2 in a Max-Cut
instance carries no equivalent of the independent-set fold, because
every bitstring is already a valid cut, so there is nothing for a
reduction rule to certify as forced. Max-Cut also does not enter the
reformulate stage the way MAXIS does: C(z) = (1/2) sum_(i,j in E) w_ij
(1 - z_i z_j) is already an unconstrained Ising objective, which is
exactly why GridIQ (Singh Roy, Piccolini, Bhatti, and Bhavsar's Q-volution
2026 hackathon report, cited as
2026_gridiq_report in references.bib), the weighted Max-Cut engine this
package generalises, needed no reformulation layer of its own. This module
carries that objective in the same QUBO-shaped form (x_i in {0, 1}
rather than z_i in {-1, +1}) so it slots into the same solve interface
the independent-set family uses, once a solve stage exists to call it.

x_i = 1 means vertex i sits on one named shore; every bitstring is
feasible, so this module has no decode step and no repair step.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from qoregraph.graphs import cut_value, edge_weight, validate_nonnegative_weights, validate_simple_undirected


@dataclass
class CutObjective:
    """The Max-Cut objective as a QUBO over x in {0, 1}^n.

    Derived by substituting z_i = 1 - 2 x_i into C(z): 1 - z_i z_j
    becomes 2 x_i + 2 x_j - 4 x_i x_j, so C(x) = sum_(i,j in E) w_ij
    (x_i + x_j - 2 x_i x_j), giving linear coefficient equal to the
    weighted degree at each vertex and quadratic coefficient -2 w_ij on
    each edge.
    """

    vertices: frozenset
    linear: dict = field(default_factory=dict)
    quadratic: dict = field(default_factory=dict)

    def evaluate(self, side) -> float:
        """C(x) for the indicator of side; every side is a feasible cut."""
        side_set = set(side)
        value = 0.0
        for v, c in self.linear.items():
            if v in side_set:
                value += c
        for pair, c in self.quadratic.items():
            u, w = tuple(pair)
            if u in side_set and w in side_set:
                value += c
        return value


def maxcut_qubo(graph: nx.Graph) -> CutObjective:
    """Build the Max-Cut QUBO for graph.

    Raises
    ------
    ValueError
        If graph carries a negative edge weight.
    TypeError
        If graph is directed or a multigraph.
    """
    validate_simple_undirected(graph)
    validate_nonnegative_weights(graph)
    vertices = frozenset(graph.nodes)
    linear = {v: 0.0 for v in vertices}
    quadratic = {}
    for u, v in graph.edges:
        w = edge_weight(graph, u, v)
        linear[u] = linear.get(u, 0.0) + w
        linear[v] = linear.get(v, 0.0) + w
        quadratic[frozenset((u, v))] = -2.0 * w
    return CutObjective(vertices=vertices, linear=linear, quadratic=quadratic)


def local_search_max_cut(graph: nx.Graph, seed: int, max_sweeps: int = 100, start=None) -> frozenset:
    """A local-search Max-Cut heuristic: flip whichever vertex gains most
    until no flip improves the cut.

    Starts from a uniformly random side assignment (seed-controlled) if
    start is None, exactly as before this parameter was added; passing
    start (any iterable of vertices, read as "this side is 1") begins
    the same accept-if-improving loop from that assignment instead, the
    warm-start entry point community_warm_start_max_cut uses. A vertex
    of graph missing from start is treated as starting on side 0, not
    an error, since a caller warm-starting from a coarser partition may
    not have assigned every vertex explicitly.

    Then repeatedly finds the vertex whose move to the other side
    increases the cut value the most and moves it, stopping when no
    vertex has a positive-gain move. The cut value strictly increases at
    every accepted move and is bounded above by the total edge weight,
    so termination in finitely many moves is guaranteed; max_sweeps
    bounds the number of full passes over every vertex as a defensive
    limit, not because the argument above needs one.

    Returns the winning side; every graph, seed, and start combination
    is reproducible.
    """
    validate_simple_undirected(graph)
    validate_nonnegative_weights(graph)
    rng = random.Random(seed)
    nodes = list(graph.nodes)
    if start is None:
        side = {v: rng.choice([0, 1]) for v in nodes}
    else:
        start_set = set(start)
        side = {v: (1 if v in start_set else 0) for v in nodes}

    def gain(v) -> float:
        total = 0.0
        for u in graph.neighbors(v):
            w = edge_weight(graph, v, u)
            total += w if side[u] == side[v] else -w
        return total

    for _ in range(max_sweeps):
        improved = False
        for v in nodes:
            if gain(v) > 1e-12:
                side[v] = 1 - side[v]
                improved = True
        if not improved:
            break
    return frozenset(v for v in nodes if side[v] == 0)


def vector_program_max_cut(
    graph: nx.Graph,
    seed: int,
    rank: int | None = None,
    restarts: int = 4,
    coordinate_sweeps: int = 60,
    hyperplane_trials: int = 30,
) -> frozenset:
    """A low-rank vector-program relaxation of the Max-Cut SDP (Burer,
    Monteiro, and Zhang's non-convex reformulation of the Goemans-
    Williamson semidefinite program), rounded by the original
    Goemans-Williamson random-hyperplane procedure.

    The Goemans-Williamson SDP (J. ACM 42, 1995) relaxes each spin z_i
    in {-1, +1} to a unit vector v_i in R^n and maximises sum_(i,j in E)
    w_ij (1 - v_i. v_j) / 2, an upper bound on the true Max-Cut value
    reached by any feasible cut, since every cut embeds into
    this relaxation at rank 1. Solving that SDP exactly needs a
    semidefinite solver this package does not depend on; Burer,
    Monteiro, and Zhang's practical alternative (Math. Program. 95, 329,
    2003) factors the Gram matrix at a fixed low rank k and optimises
    the unit vectors directly, which is what this function does: 1
    vertex's optimal unit vector, holding every other vertex fixed, is
    exactly the direction opposite the weighted sum of its neighbours'
    current vectors (v_i = -g_i / |g_i|, g_i = sum_j w_ij v_j), because
    that is what maximises -v_i. g_i over unit vectors, so 1 coordinate
    sweep can only raise or hold the relaxed objective, never lower it;
    this is checked in the test suite as a monotonicity
    invariant. Several random restarts (the
    non-convex objective has local optima) and, for each restart,
    several random-hyperplane roundings (a vector configuration embeds
    many candidate cuts, 1 per hyperplane) are tried, and the
    best-scoring feasible cut found across all of them is returned;
    every candidate is a cut, so this never returns anything
    infeasible even when the relaxation or the rounding is loose.

    rank defaults to the Barvinok-Pataki bound, the smallest k for
    which a rank-k solution is guaranteed to reach the same optimum as
    the full-rank SDP, ceil((sqrt(8 * m + 1) - 1) / 2) where m is the
    vertex count, capped at m itself for tiny graphs.

    Raises
    ------
    ValueError
        If graph carries a negative edge weight, restarts < 1,
        coordinate_sweeps < 1, or hyperplane_trials < 1.
    TypeError
        If graph is directed or a multigraph.
    """
    validate_simple_undirected(graph)
    validate_nonnegative_weights(graph)
    if restarts < 1:
        raise ValueError(f"restarts must be at least 1, got {restarts}")
    if coordinate_sweeps < 1:
        raise ValueError(f"coordinate_sweeps must be at least 1, got {coordinate_sweeps}")
    if hyperplane_trials < 1:
        raise ValueError(f"hyperplane_trials must be at least 1, got {hyperplane_trials}")

    nodes = list(graph.nodes)
    m = len(nodes)
    if m == 0:
        return frozenset()
    if rank is None:
        rank = min(m, max(1, int(np.ceil((np.sqrt(8 * m + 1) - 1) / 2))))

    index = {v: i for i, v in enumerate(nodes)}
    weight = np.zeros((m, m))
    for u, v in graph.edges:
        w = edge_weight(graph, u, v)
        weight[index[u], index[v]] = w
        weight[index[v], index[u]] = w

    rng = np.random.default_rng(seed)
    best_side: frozenset = frozenset()
    best_value = -1.0

    for restart in range(restarts):
        vectors = rng.normal(size=(m, rank))
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        vectors /= norms

        for _ in range(coordinate_sweeps):
            for i in range(m):
                row = weight[i]
                if not np.any(row):
                    continue
                gradient = row @ vectors
                gnorm = np.linalg.norm(gradient)
                if gnorm > 1e-12:
                    vectors[i] = -gradient / gnorm

        for _ in range(hyperplane_trials):
            hyperplane = rng.normal(size=rank)
            signs = vectors @ hyperplane >= 0.0
            side = frozenset(nodes[i] for i in range(m) if signs[i])
            value = cut_value(graph, side)
            if value > best_value:
                best_side, best_value = side, value

    return best_side


def community_warm_start_max_cut(graph: nx.Graph, seed: int = 1, max_sweeps: int = 100) -> frozenset:
    """A community-coarsened warm start for Max-Cut: detect communities,
    coarsen to a quotient graph, solve the coarse cut, lift back to the
    original vertices, then refine with local_search_max_cut from that
    lifted assignment rather than a random one.

    Follows the algorithm named "community-coarsened warm start" in the
    GridIQ report (Singh Roy,
    Piccolini, Bhatti, and Bhavsar's GridIQ report, Section 6.2, the
    weighted Max-Cut MPES case study; not to be confused with Angara et
    al.'s separate "Experimental Workflows" paper this package was also
    compared against, see docs/comparison_angara.md), itself citing
    Reichardt and Bornholdt (Phys. Rev. E 74, 016110, 2006) for the
    physical grounding (community detection as a Potts spin-glass
    ground state) and
    following the same 5-step recipe: partition into communities,
    build a quotient graph whose inter-community edge weight is the sum
    of the original edges crossing between the 2 communities, solve the
    quotient exactly if it is small enough for exact_max_cut (otherwise
    with vector_program_max_cut), lift every vertex in a community to
    its community's own side, and refine on the ORIGINAL objective with
    local_search_max_cut, never on the coarse one, so the returned cut
    value can only be at least as good as an un-warm-started local
    search's typical result, never merely as good as the coarse
    solve's own value.

    Communities come from networkx's Louvain implementation (patch.
    louvain_patches), the same one patch.py's own decomposition already
    uses, not reimplemented here.
    """
    from qoregraph.solvers.exact import MAX_EXACT_N, exact_max_cut
    from qoregraph.preconditioning.patch import louvain_patches

    validate_simple_undirected(graph)
    validate_nonnegative_weights(graph)
    communities = louvain_patches(graph, seed=seed)
    community_of = {}
    for index, community in enumerate(communities):
        for v in community:
            community_of[v] = index

    quotient = nx.Graph()
    quotient.add_nodes_from(range(len(communities)))
    for u, v in graph.edges:
        cu, cv = community_of[u], community_of[v]
        if cu == cv:
            continue  # an intra-community edge cannot affect the coarse cut
        w = edge_weight(graph, u, v)
        if quotient.has_edge(cu, cv):
            quotient[cu][cv]["weight"] += w
        else:
            quotient.add_edge(cu, cv, weight=w)

    if quotient.number_of_nodes() <= MAX_EXACT_N:
        coarse_side, _ = exact_max_cut(quotient)
    else:
        coarse_side = vector_program_max_cut(quotient, seed=seed)

    lifted = set()
    for index, community in enumerate(communities):
        if index in coarse_side:
            lifted.update(community)

    return local_search_max_cut(graph, seed=seed, max_sweeps=max_sweeps, start=lifted)


def correlation_matrix_precondition_max_cut(
    graph: nx.Graph,
    angles,
    radius: int | None = None,
    sweeps: int = 300,
    seed: int = 1,
) -> tuple[frozenset, dict]:
    """Dupont, Oberoi, and Sundar's quantum preconditioning (arXiv:
    2502.18570), for Max-Cut: replace every edge weight w_ij with the
    p-layer QAOA correlator <Z_i Z_j>_p (Eq. 2 of that paper; p is
    len(angles) // 2, read the same way light_cone_correlator itself
    reads it, not a separate argument here), anneal the resulting
    (generally signed) objective with the same classical back-end
    anneal.anneal_qubo already provides, then refine the decoded side
    on the ORIGINAL weights with local_search_max_cut, exactly the
    evaluation discipline both that paper and the GridIQ report built
    on it insist on: any intermediate transformation is judged only by
    the final score computed on the original objective.

    Each correlator is computed on the light-cone-restricted induced
    subgraph around its edge (lightcone.light_cone_correlator), not the
    full graph, following Section III B 1 of the same paper: a p-layer
    QAOA circuit cannot correlate 2 qubits beyond graph distance p of
    each other, so restricting the circuit to that neighbourhood
    reproduces the full-circuit correlator exactly, letting this reach
    graphs far larger than qaoa.MAX_STATEVECTOR_N would allow for the
    unrestricted circuit, provided each individual light cone stays
    under that cap (radius defaults to p, the same default
    light_cone_correlator itself uses, and every light cone this
    package's own committed instances produce at the depths tested here
    stays well under the cap; a caller with a oversized light
    cone gets qaoa.py's own ValueError).

    Unlike a graph.CutObjective, the preconditioned objective's
    "weights" (the correlators) can be negative, so it is built directly
    from linear and quadratic dictionaries here rather than through
    maxcut_qubo, which enforces non-negative weights as a real
    restriction on what counts as a Max-Cut instance, correctly, for
    every other caller.

    Returns (side, correlations): side is the refined cut on the
    original graph; correlations maps each edge (as a frozenset pair)
    to its estimated correlator, for a caller wanting to inspect or
    reuse the preconditioned objective directly.
    """
    from qoregraph.quantum.lightcone import light_cone_correlator

    validate_simple_undirected(graph)
    validate_nonnegative_weights(graph)

    correlations = {
        frozenset((u, v)): light_cone_correlator(graph, maxcut_qubo, u, v, angles, radius=radius)
        for u, v in graph.edges
    }

    linear = {v: 0.0 for v in graph.nodes}
    quadratic = {}
    for pair, z_ij in correlations.items():
        u, v = tuple(pair)
        linear[u] += z_ij
        linear[v] += z_ij
        quadratic[pair] = -2.0 * z_ij
    preconditioned = CutObjective(vertices=frozenset(graph.nodes), linear=linear, quadratic=quadratic)

    from qoregraph.solvers.anneal import anneal_qubo

    annealed = anneal_qubo(preconditioned, start=None, sweeps=sweeps, seed=seed)
    refined = local_search_max_cut(graph, seed=seed, start=annealed.chosen)
    return refined, correlations


__all__ = [
    "CutObjective",
    "community_warm_start_max_cut",
    "correlation_matrix_precondition_max_cut",
    "local_search_max_cut",
    "maxcut_qubo",
    "vector_program_max_cut",
]
