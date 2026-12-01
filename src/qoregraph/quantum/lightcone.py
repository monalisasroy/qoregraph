"""Light-cone restriction: the tensor-network-contraction pillar.

A correlator <Z_i Z_j> after a p-layer QAOA circuit depends only on a
finite neighbourhood of i and j, because neither the cost unitary (every
term diagonal, so Z operators are invariant under it) nor the mixer
(strictly single-qubit) can move an operator's support to a vertex it
is not graph-adjacent to. Working backward from Z_i Z_j through p
layers, the operator's support grows by at most 1 graph hop per layer,
so after p layers it is contained in the ball of radius p around {i,
j}: this is the argument qaoa.py's module docstring states.

Restricting the whole p-layer circuit to the induced subgraph on that
ball and simulating it exactly reproduces the full-graph correlator,
which lets correlator estimation reach kernels much larger than
qaoa.py's MAX_STATEVECTOR_N cap allows for the full system, provided
the light cone itself stays small; this is the same shape of argument
as an exact statevector engine giving way to a tensor-network method at
scale, here made exact by locality rather than by a bond-dimension
truncation.

The exact boundary condition (which edges at the boundary of the ball
matter) is checked beyond the operator-growth argument: it is
checked in the test suite against full-system simulation on many small
random graphs, radius by radius, so the radius used here is the one the
tests confirm is sufficient and correct, not the one that seemed
plausible on paper.
"""

from __future__ import annotations

import networkx as nx

from qoregraph.quantum.ising import qubo_to_ising
from qoregraph.quantum.qaoa import correlator, gate_statevector


def light_cone_subgraph(graph: nx.Graph, vertices, radius: int) -> set:
    """Every vertex within graph distance radius of any vertex in vertices.

    A breadth-first ball grown from a set of sources, not a single
    vertex, since a correlator's light cone is the union of the 2
    endpoints' individual light cones.
    """
    frontier = set(vertices)
    seen = set(frontier)
    for _ in range(radius):
        next_frontier = set()
        for v in frontier:
            next_frontier.update(graph.neighbors(v))
        next_frontier -= seen
        seen.update(next_frontier)
        frontier = next_frontier
        if not frontier:
            break
    return seen


def light_cone_correlator(graph: nx.Graph, qubo_builder, i, j, angles, radius: int | None = None) -> float:
    """<Z_i Z_j> after len(angles) // 2 QAOA layers, computed on the
    light-cone-restricted induced subgraph rather than the whole graph.

    qubo_builder is a 1-argument function (a graph) -> an object with
   .vertices /.linear /.quadratic, i.e. reformulate.penalty_qubo,
    reformulate.profit_cover_weighted_qubo, or maxcut.maxcut_qubo, called on the
    restricted subgraph rather than the original, so the reformulation
    itself is recomputed on the smaller instance, not sliced out of a
    precomputed full-graph QUBO.

    radius defaults to the QAOA depth p (len(angles) // 2); passing a
    smaller radius is how the test suite finds the true minimal radius
    empirically, and is not intended for production use, where the
    default is the one the test suite has confirmed sufficient.
    """
    p = len(angles) // 2
    if radius is None:
        radius = p
    cone = light_cone_subgraph(graph, [i, j], radius)
    restricted = graph.subgraph(cone).copy()
    qubo = qubo_builder(restricted)
    model = qubo_to_ising(qubo)
    state = gate_statevector(model, angles)
    return correlator(state, model.n, model.index[i], model.index[j])


__all__ = ["light_cone_correlator", "light_cone_subgraph"]
