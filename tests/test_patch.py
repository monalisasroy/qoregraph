"""Cross-checks for patch improvement.

The central claim under test: boundary_conditioned_qubo is an exact
restriction of the full QUBO, not an approximation, checked by brute
force against the full QUBO evaluated at the same combined assignment.
Everything downstream (improve_by_patches never decreasing the
objective) follows from that plus the accept-if-improving logic being
implemented correctly, which is checked too.
"""

from __future__ import annotations

import itertools

import networkx as nx
import numpy as np
import pytest

from qoregraph.graphs import cut_value
from qoregraph.solvers.maxcut import CutObjective, maxcut_qubo
from qoregraph.preconditioning.patch import (
    boundary_conditioned_qubo,
    default_patch_angles,
    greedy_modularity_patches,
    improve_by_patches,
    light_cone_patches,
    louvain_patches,
    patch_coverage,
    patch_efficiency,
    propose_patch_update,
)
from qoregraph.reduction.reformulate import penalty_qubo


# --- boundary_conditioned_qubo is an exact restriction -----------------------


@pytest.mark.parametrize("seed", range(10))
def test_boundary_conditioned_qubo_is_an_exact_restriction(seed):
    """The restricted QUBO correctly omits any contribution from
    interactions entirely outside the patch (other fixed vertices'
    own linear weights, and edges between 2 fixed vertices), since
    those are constant with respect to the patch's own variables and
    irrelevant to what improve_by_patches decides on. So the
    claim checked here is not restricted_value == full_value, which a
    first draft of this test wrongly asserted and which failed on 7 of
    10 seeds; it is that full_value minus restricted_value is the same
    constant across every possible patch assignment for a given
    fixed_x, which is the precise sense in which the restriction is
    exact: it reproduces every relative change the full objective
    would show as the patch's own variables vary, holding the rest
    fixed, which is exactly what an accept-if-improving decision needs.
    """
    g = nx.erdos_renyi_graph(9, 0.35, seed=seed)
    full_qubo = penalty_qubo(g)
    patch = {0, 1, 2, 3}
    outside = set(g.nodes) - patch
    fixed_x = {v: (v + seed) % 2 for v in outside}

    restricted = boundary_conditioned_qubo(full_qubo, patch, fixed_x)

    offsets = []
    for bits in itertools.product([0, 1], repeat=len(patch)):
        patch_assignment = {v for v, b in zip(sorted(patch), bits) if b}
        restricted_value = restricted.evaluate(patch_assignment)

        full_assignment = set(patch_assignment)
        full_assignment |= {v for v, x in fixed_x.items() if x == 1}
        full_value = full_qubo.evaluate(full_assignment)

        offsets.append(full_value - restricted_value)

    assert all(o == pytest.approx(offsets[0]) for o in offsets), offsets


def test_boundary_conditioned_qubo_drops_boundary_edges_from_quadratic():
    g = nx.path_graph(5)  # 0-1-2-3-4
    full_qubo = penalty_qubo(g)
    patch = {0, 1}  # edge (1, 2) crosses the boundary
    restricted = boundary_conditioned_qubo(full_qubo, patch, fixed_x={2: 1, 3: 0, 4: 0})
    for pair in restricted.quadratic:
        u, v = tuple(pair)
        assert u in patch and v in patch  # no boundary-crossing pair survives


def test_boundary_conditioned_qubo_keeps_fully_internal_edges():
    g = nx.path_graph(5)
    full_qubo = penalty_qubo(g)
    patch = {0, 1, 2}
    restricted = boundary_conditioned_qubo(full_qubo, patch, fixed_x={3: 0, 4: 0})
    assert frozenset((0, 1)) in restricted.quadratic
    assert frozenset((1, 2)) in restricted.quadratic


# --- decomposition -------------------------------------------------------


def test_louvain_patches_partition_the_vertex_set():
    g = nx.karate_club_graph()
    patches = louvain_patches(g, seed=1)
    covered = set()
    for patch in patches:
        assert not (covered & patch), "patches overlap"
        covered |= patch
    assert covered == set(g.nodes)


def test_greedy_modularity_patches_partition_the_vertex_set():
    g = nx.karate_club_graph()
    patches = greedy_modularity_patches(g)
    covered = set()
    for patch in patches:
        assert not (covered & patch)
        covered |= patch
    assert covered == set(g.nodes)


def test_greedy_modularity_patches_handles_a_real_reduced_kernel():
    """Regression test: a kernel from reduce.py can legitimately mix
    plain integer vertices with synthetic ("__fold__", n) tuple
    vertices, and networkx's greedy-modularity implementation raises
    TypeError on that mix (its priority queue's tie-break compares
    labels directly). Found by running the actual CLI precondition/
    patch commands on a real instance, not by any test in this file,
    since every other test here builds its patches directly from an
    unreduced synthetic or karate-club graph, never from reduce.py's
    own output."""
    from qoregraph.reduction.reduce import reduce_independent_set

    g = nx.erdos_renyi_graph(30, 0.15, seed=0)
    result = reduce_independent_set(g)
    assert any(isinstance(v, tuple) for v in result.kernel.nodes), (
        "this seed no longer produces a fold vertex; pick a different one "
        "so this test still exercises the mixed-label case"
    )
    patches = greedy_modularity_patches(result.kernel)  # must not raise
    covered = set()
    for patch in patches:
        assert not (covered & patch)
        covered |= patch
    assert covered == set(result.kernel.nodes)


def test_louvain_patches_handles_a_real_reduced_kernel_too():
    """Louvain did not show the TypeError greedy-modularity did on the
    same mixed-label kernel, confirmed directly,
    but is checked here too so a future networkx version regressing
    this is caught either way."""
    from qoregraph.reduction.reduce import reduce_independent_set

    g = nx.erdos_renyi_graph(30, 0.15, seed=0)
    result = reduce_independent_set(g)
    patches = louvain_patches(result.kernel, seed=1)  # must not raise
    covered = set()
    for patch in patches:
        covered |= patch
    assert covered == set(result.kernel.nodes)


# --- propose_patch_update -----------------------------------------------


def test_propose_patch_update_returns_a_subset_of_the_patch():
    g = nx.erdos_renyi_graph(6, 0.4, seed=1)
    full_qubo = penalty_qubo(g)
    patch = {0, 1, 2}
    restricted = boundary_conditioned_qubo(full_qubo, patch, fixed_x={3: 0, 4: 1, 5: 0})
    proposal = propose_patch_update(restricted, angles=[0.3, 0.5], seed=1)
    assert proposal <= patch


# --- improve_by_patches never decreases the objective ------------------------


@pytest.mark.parametrize("seed", range(8))
def test_improve_by_patches_never_decreases_the_objective(seed):
    g = nx.erdos_renyi_graph(12, 0.25, seed=seed)
    full_qubo = penalty_qubo(g)
    patches = louvain_patches(g, seed=seed)

    rng = np.random.default_rng(seed)
    start = frozenset(v for v in g.nodes if rng.random() < 0.5)
    start_value = full_qubo.evaluate(start)

    updated = improve_by_patches(g, penalty_qubo, start, patches, seed=seed)
    updated_value = full_qubo.evaluate(updated)

    assert updated_value >= start_value - 1e-9


def test_improve_by_patches_with_greedy_modularity_decomposition():
    g = nx.erdos_renyi_graph(15, 0.2, seed=3)
    full_qubo = penalty_qubo(g)
    patches = greedy_modularity_patches(g)
    start = frozenset()  # empty candidate, worst case
    updated = improve_by_patches(g, penalty_qubo, start, patches, seed=1)
    assert full_qubo.evaluate(updated) >= full_qubo.evaluate(start) - 1e-9


def test_improve_by_patches_is_reproducible():
    g = nx.erdos_renyi_graph(10, 0.3, seed=2)
    patches = louvain_patches(g, seed=2)
    start = frozenset({0, 3, 6})
    first = improve_by_patches(g, penalty_qubo, start, patches, seed=5)
    second = improve_by_patches(g, penalty_qubo, start, patches, seed=5)
    assert first == second


def test_improve_by_patches_skips_an_oversized_patch_rather_than_crashing():
    """Regression test: a patch larger than MAX_STATEVECTOR_N used to
    propagate the exact-simulation guard's ValueError all the way up
    through the CLI as a raw traceback (found while building
    docs/usage.md and running patch on qoblib_c125_9, whose
    greedy-modularity decomposition produces a community above the
    cap). An oversized patch is now treated as a rejected proposal:
    skipped, left unchanged, not fatal to the rest of the sweep."""
    from qoregraph.quantum.qaoa import MAX_STATEVECTOR_N

    g = nx.erdos_renyi_graph(MAX_STATEVECTOR_N + 5, 0.5, seed=1)
    full_qubo = penalty_qubo(g)
    oversized_patch = set(g.nodes)  # 1 patch, larger than the cap
    start = frozenset()
    updated = improve_by_patches(g, penalty_qubo, start, [oversized_patch], seed=1)  # must not raise
    assert updated == start  # the only patch was skipped, so nothing changed
    assert full_qubo.evaluate(updated) == pytest.approx(full_qubo.evaluate(start))


# --- default_patch_angles -----------------------------------------------


def test_default_patch_angles_has_the_right_length():
    result = default_patch_angles(p=2, seed=1)
    assert len(result.angles) == 4  # 2 layers, gamma + beta each
    assert result.trained_on_n == 8


# --- Max-Cut compatibility (boundary_conditioned_qubo generalisation) -------


def test_boundary_conditioned_qubo_returns_cutobjective_for_maxcut():
    """Regression test for the bug this generalisation fixed: a hardcoded
    reformulate.QUBO(...) construction inside boundary_conditioned_qubo
    raised AttributeError the moment a maxcut.CutObjective (no.route
    field) was passed in, which meant patch.py could not be used for
    Max-Cut at all. type(full_qubo)(...) fixes this without weakening
    anything for the independent-set family, checked separately below.
    """
    g = nx.erdos_renyi_graph(10, 0.4, seed=1)
    full_qubo = maxcut_qubo(g)
    patch = {0, 1, 2}
    outside = set(g.nodes) - patch
    fixed_x = {v: 0 for v in outside}
    restricted = boundary_conditioned_qubo(full_qubo, patch, fixed_x)
    assert isinstance(restricted, CutObjective)
    assert not hasattr(restricted, "route")


def test_boundary_conditioned_qubo_still_returns_qubo_for_independent_set():
    """The independent-set family's own route/offset fields survive the
    generalisation unchanged."""
    g = nx.erdos_renyi_graph(10, 0.4, seed=2)
    full_qubo = penalty_qubo(g)
    patch = {0, 1, 2}
    outside = set(g.nodes) - patch
    fixed_x = {v: 0 for v in outside}
    restricted = boundary_conditioned_qubo(full_qubo, patch, fixed_x)
    from qoregraph.reduction.reformulate import QUBO

    assert isinstance(restricted, QUBO)
    assert restricted.route == full_qubo.route


@pytest.mark.parametrize("seed", range(10))
def test_improve_by_patches_never_lowers_the_maxcut_objective(seed):
    g = nx.erdos_renyi_graph(16, 0.3, seed=seed)
    full_qubo = maxcut_qubo(g)
    patches = louvain_patches(g, seed=seed)
    angles = default_patch_angles(p=1, seed=1, qubo_builder=maxcut_qubo).angles
    rng = np.random.default_rng(seed)
    start = frozenset(v for v in g.nodes if rng.random() < 0.5)
    before = full_qubo.evaluate(start)
    after_set = improve_by_patches(g, maxcut_qubo, start, patches, angles=angles, seed=seed)
    after = full_qubo.evaluate(after_set)
    assert after >= before - 1e-9


def test_default_patch_angles_maxcut_builder_differs_from_default():
    """qubo_builder changes what gets trained on, not silently
    ignored."""
    is_angles = default_patch_angles(p=1, seed=1).angles
    maxcut_angles = default_patch_angles(p=1, seed=1, qubo_builder=maxcut_qubo).angles
    assert not np.allclose(is_angles, maxcut_angles)


# --- light-cone patches (edge_union family) and its metrics -----------------


def test_light_cone_patches_one_per_edge():
    g = nx.erdos_renyi_graph(12, 0.3, seed=3)
    patches = light_cone_patches(g, radius=1)
    assert len(patches) == g.number_of_edges()


def test_light_cone_patches_each_patch_contains_its_own_edge():
    g = nx.erdos_renyi_graph(10, 0.35, seed=4)
    patches = light_cone_patches(g, radius=1)
    for (u, v), patch in zip(g.edges, patches):
        assert u in patch and v in patch


def test_patch_coverage_is_one_for_light_cone_at_radius_one():
    """Radius >= 0 already guarantees every edge's own 2 endpoints are in
    its own patch, so every edge is trivially covered by construction;
    coverage must be exactly 1.0."""
    g = nx.erdos_renyi_graph(14, 0.25, seed=5)
    patches = light_cone_patches(g, radius=1)
    assert patch_coverage(g, patches) == pytest.approx(1.0)


def test_patch_coverage_zero_for_no_patches_on_edged_graph():
    g = nx.erdos_renyi_graph(8, 0.4, seed=6)
    assert patch_coverage(g, []) == 0.0


def test_patch_coverage_zero_on_edgeless_graph():
    g = nx.Graph()
    g.add_nodes_from(range(5))
    assert patch_coverage(g, []) == 0.0


def test_patch_efficiency_zero_when_patches_are_empty():
    g = nx.erdos_renyi_graph(8, 0.4, seed=7)
    assert patch_efficiency(g, [set(), set()]) == 0.0


def test_patch_efficiency_matches_hand_computation():
    """A checkable case, verified numerically before being pinned here
    by hand: on a 6-cycle, the
    radius-1 ball around any edge's 2 endpoints reaches 4 vertices (the
    2 endpoints plus 1 further neighbour on each side), every patch
    covers the full 6-edge set between them (coverage 1.0, checked
    above for the general claim), so efficiency = |E| / sum(|patch|) =
    6 / (6 * 4) = 0.25.
    """
    g = nx.cycle_graph(6)
    patches = light_cone_patches(g, radius=1)
    assert all(len(p) == 4 for p in patches)
    assert patch_efficiency(g, patches) == pytest.approx(0.25)
