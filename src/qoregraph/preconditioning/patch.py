"""Sequential patch improvement: boundary-conditioned QAOA over community
patches, fixed angles, accept only if the update improves the objective.

Decomposition is 1 of 3 families: Louvain or greedy modularity (both
from networkx's own community module, not reimplemented here, and both
partitioning the vertex set into disjoint communities), or light-cone
("edge_union", 1 overlapping patch per edge; see light_cone_patches,
patch_coverage, and patch_efficiency below). A patch's boundary-conditioned
circuit is built by folding every edge that crosses the patch boundary
into a linear field on its in-patch endpoint, using the CURRENT global
solution's value for the out-of-patch endpoint: an edge (i, j) with i in
the patch and j fixed contributes c_ij * x_j to i's linear coefficient
and drops out of the quadratic terms entirely, since j is a constant,
not a variable, inside this patch's own QUBO. This reproduces every
relative change the full QUBO would show as the patch's own variables
vary, holding the rest fixed, exactly: the restricted QUBO's value
differs from the full QUBO's value (evaluated at the same combined
assignment) by a fixed constant, the contribution from interactions
entirely outside the patch, the same constant for every possible patch
assignment given a fixed_x. That is the precise sense checked in the
test suite by brute force, not literal equality of the 2 values, which
the restricted QUBO correctly does not reproduce, since it has no
reason to carry a contribution from vertices it never varies.

Angles are fixed across every patch and every round, not trained
per-patch, the fixed heuristic angles of the GridIQ
report. This module does not reproduce a specific
external paper's angle values (Wurtz and Love or otherwise), since the
source material for the exact schedule is not available to verify; the
default here is trained once, by the same CVaR machinery train.py
already has, on a small representative synthetic patch, and reused
everywhere, which is a transferable-angles technique in its
own right and is stated as this package's own choice rather than
attributed to an unverified source.

Given benchmark.py's finding that exact QAOA simulation is far slower
in total time than classical annealing at every kernel size reachable
here, this module is built and cross-checked for correctness (the
boundary restriction is exact, the accept-if-improving loop never
worsens the objective, decomposition behaves as networkx's own
community functions promise), not benchmarked for a speed claim this
package already has reason to expect it cannot support.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np

from qoregraph.quantum.ising import qubo_to_ising
from qoregraph.quantum.qaoa import gate_statevector
from qoregraph.reduction.reformulate import QUBO
from qoregraph.quantum.train import DEFAULT_ALPHA, train_angles_fast

DEFAULT_PATCH_DEPTH = 1


def louvain_patches(graph: nx.Graph, seed: int = 1) -> list:
    """Vertex sets from networkx's Louvain community detection."""
    return [set(c) for c in nx.community.louvain_communities(graph, seed=seed)]


def greedy_modularity_patches(graph: nx.Graph) -> list:
    """Vertex sets from networkx's greedy-modularity community detection.

    A kernel graph can legitimately mix original vertex labels with
    synthetic fold-vertex labels from reduce.py (plain integers beside
    ("__fold__", n) tuples), and networkx's greedy-modularity
    implementation raises TypeError on that mix, since its internal
    priority queue breaks ties by comparing labels directly and Python
    does not order an int against a tuple. Relabelling to a single,
    always-comparable type (str) before the call and mapping the result
    back afterward sidesteps this without changing which communities
    are found, since the relabelling is a bijection and modularity
    depends only on the graph's structure, not its vertex labels; this
    appears on the actual CLI path on a real reduced
    kernel, and none of this module's own unit tests
    had reduced a graph with folds before calling this function.
    """
    relabelled = nx.convert_node_labels_to_integers(graph, label_attribute="original")
    communities = nx.community.greedy_modularity_communities(relabelled)
    return [
        {relabelled.nodes[v]["original"] for v in community} for community in communities
    ]


def light_cone_patches(graph: nx.Graph, radius: int = 1) -> list:
    """1 patch per edge: the radius-hop ball around that edge's 2
    endpoints (lightcone.light_cone_subgraph), the "edge_union" patch
    family named in Section 7.6 of the GridIQ report (Singh Roy, Piccolini, Bhatti, and Bhavsar's
    GridIQ report, not to be confused with Angara et al.'s separate
    "Experimental Workflows" paper this package was also compared
    against, see docs/comparison_angara.md), itself following the
    light-cone locality argument in Dupont, Oberoi, and Sundar,
    arXiv:2502.18570, Section III B 1.

    Unlike louvain_patches and greedy_modularity_patches, which
    partition the vertex set into disjoint communities, these patches
    typically overlap heavily (2 edges sharing a vertex have
    intersecting balls); this is not a defect, since an edge-centred
    correlation-estimation patch family is built to cover edges, not to
    partition vertices. patch_coverage and patch_efficiency below give
    this family's own auditable metrics, following Eq. 7 of the same
    report.
    """
    from qoregraph.quantum.lightcone import light_cone_subgraph

    return [light_cone_subgraph(graph, [u, v], radius) for u, v in graph.edges]


def patch_coverage(graph: nx.Graph, patches: list) -> float:
    """cov(P) = |union_k E(P_k)| / |E(graph)|: the fraction of graph's own
    edges with both endpoints inside at least 1 common patch, following
    Eq. 7 of the GridIQ report named in light_cone_patches's
    docstring. Returns 0.0 for an edgeless graph rather than dividing by
    0.
    """
    total_edges = graph.number_of_edges()
    if total_edges == 0:
        return 0.0
    covered = set()
    for patch in patches:
        covered.update(frozenset(e) for e in graph.subgraph(patch).edges)
    return len(covered) / total_edges


def patch_efficiency(graph: nx.Graph, patches: list) -> float:
    """CEQ(P) = |union_k E(P_k)| / sum_k |V(P_k)|: correlations-estimated
    per qubit spent, the resource-efficiency proxy from the same Eq. 7.
    Returns 0.0 if every patch is empty, rather than dividing by 0.
    """
    total_qubits = sum(len(patch) for patch in patches)
    if total_qubits == 0:
        return 0.0
    covered = set()
    for patch in patches:
        covered.update(frozenset(e) for e in graph.subgraph(patch).edges)
    return len(covered) / total_qubits


def boundary_conditioned_qubo(full_qubo, patch_vertices, fixed_x: dict):
    """Restrict full_qubo to patch_vertices, folding every boundary edge
    into a linear term using fixed_x's value for the out-of-patch
    endpoint.

    fixed_x maps every vertex outside patch_vertices that has an edge
    into the patch to its current value in {0, 1}; a vertex missing
    from fixed_x is treated as contributing nothing (only relevant if
    the caller is deliberately restricting to a sub-boundary).

    Returns the same type full_qubo was (reformulate.QUBO for the
    independent-set family, maxcut.CutObjective for Max-Cut), built
    from whichever of its own fields exist, rather than a hardcoded
    reformulate.QUBO: reformulate.QUBO carries route and offset,
    maxcut.CutObjective carries neither, and constructing the wrong
    type here was the reason this module could not be used for Max-Cut
    at all before this check caught it, since a hardcoded
    reformulate.QUBO(...) call raises AttributeError the moment a
    caller reads its (nonexistent).route back off a CutObjective.
    """
    patch_set = set(patch_vertices)
    linear = {v: full_qubo.linear.get(v, 0.0) for v in patch_set}
    quadratic: dict = {}
    for pair, c in full_qubo.quadratic.items():
        u, v = tuple(pair)
        u_in, v_in = u in patch_set, v in patch_set
        if u_in and v_in:
            quadratic[pair] = c
        elif u_in and not v_in:
            linear[u] = linear.get(u, 0.0) + c * fixed_x.get(v, 0)
        elif v_in and not u_in:
            linear[v] = linear.get(v, 0.0) + c * fixed_x.get(u, 0)
    extra = {}
    if hasattr(full_qubo, "route"):
        extra["route"] = full_qubo.route
    if hasattr(full_qubo, "offset"):
        extra["offset"] = full_qubo.offset
    return type(full_qubo)(vertices=frozenset(patch_set), linear=linear, quadratic=quadratic, **extra)


@dataclass(frozen=True)
class DefaultAngles:
    """A fixed angle schedule trained once on a small synthetic patch and
    reused everywhere, this package's own transferable-angles choice."""

    angles: np.ndarray
    trained_on_n: int


def default_patch_angles(p: int = DEFAULT_PATCH_DEPTH, seed: int = 1, qubo_builder=None) -> DefaultAngles:
    """Train once, on a small Erdos-Renyi patch, and freeze the result.

    qubo_builder defaults to reformulate.penalty_qubo (the original,
    independent-set-family choice); pass maxcut.maxcut_qubo to train
    angles appropriate for a Max-Cut patch instead, since the 2
    objectives' landscapes differ and angles trained on one are not
    asserted to transfer to the other.
    """
    if qubo_builder is None:
        from qoregraph.reduction.reformulate import penalty_qubo as qubo_builder  # noqa: PLC0414

    template = nx.erdos_renyi_graph(8, 0.4, seed=seed)
    qubo = qubo_builder(template)
    model = qubo_to_ising(qubo)
    training = train_angles_fast(model, qubo, p=p, alpha=DEFAULT_ALPHA, seed=seed, max_evaluations=60)
    return DefaultAngles(angles=training.angles, trained_on_n=template.number_of_nodes())


def propose_patch_update(patch_qubo: QUBO, angles, seed: int) -> frozenset:
    """Sample 1 candidate assignment for a patch from the fixed-angle
    circuit's own distribution, weighted by its exact probabilities.
    """
    model = qubo_to_ising(patch_qubo)
    state = gate_statevector(model, angles)
    probabilities = np.abs(state) ** 2
    rng = np.random.default_rng(seed)
    outcome = rng.choice(len(probabilities), p=probabilities)
    return frozenset(model.vertices[i] for i in range(model.n) if not (outcome >> i) & 1)


def improve_by_patches(
    graph: nx.Graph,
    qubo_builder,
    current: frozenset,
    patches: list,
    angles=None,
    seed: int = 1,
) -> frozenset:
    """1 sweep over patches: propose an update per patch, keep it only if
    the global objective does not decrease.

    current is the full-graph candidate (any vertex subset, not
    necessarily feasible); patches is a list of vertex sets, typically
    from louvain_patches or greedy_modularity_patches. Returns the
    updated full-graph candidate; never returns something with a lower
    qubo_builder(graph).evaluate() than current, since every proposal
    that would lower it is rejected.

    A patch larger than qaoa.MAX_STATEVECTOR_N is skipped outright
    (left as it was in current), the same outcome as a proposal that
    would not have improved things, rather than raising: the greedy or
    Louvain decomposition does not guarantee every community stays
    under the exact-simulation cap, and 1 oversized community should
    not fail an otherwise-workable sweep over the rest.
    """
    from qoregraph.quantum.qaoa import MAX_STATEVECTOR_N

    if angles is None:
        angles = default_patch_angles().angles
    full_qubo = qubo_builder(graph)
    chosen = set(current)
    current_value = full_qubo.evaluate(chosen)

    for patch_index, patch in enumerate(patches):
        if len(patch) == 0:
            continue
        if len(patch) > MAX_STATEVECTOR_N:
            continue
        outside = set(graph.nodes) - patch
        fixed_x = {v: (1 if v in chosen else 0) for v in outside}
        patch_qubo = boundary_conditioned_qubo(full_qubo, patch, fixed_x)
        proposal = propose_patch_update(patch_qubo, angles, seed=seed + patch_index)

        candidate = (chosen - patch) | proposal
        candidate_value = full_qubo.evaluate(candidate)
        if candidate_value >= current_value:
            chosen, current_value = candidate, candidate_value

    return frozenset(chosen)


__all__ = [
    "DefaultAngles",
    "boundary_conditioned_qubo",
    "default_patch_angles",
    "greedy_modularity_patches",
    "improve_by_patches",
    "light_cone_patches",
    "louvain_patches",
    "patch_coverage",
    "patch_efficiency",
    "propose_patch_update",
]
