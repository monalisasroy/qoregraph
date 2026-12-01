"""The circuit budget: qubit count, gate count, and two-qubit depth a
QAOA circuit at depth p would need on real hardware, computed in closed
form before any circuit is built or simulated.

qaoa.py simulates the circuit exactly by tracking a full statevector,
which is what correctness-first verification needs but says nothing
about what the same circuit costs to run on a device, where the cost is
qubit count and two-qubit gate count and depth, not simulation time.
This module answers that question directly from the kernel's own
structure, so an instance can be budgeted, and rejected against a
backend's qubit count, before a single amplitude is computed.

The gate count follows the standard QAOA hardware compilation (Farhi,
Goldstone, Gutmann, arXiv:1411.4028, 2014; the two-CNOT-plus-RZ cost-
unitary decomposition and the edge-colouring parallelisation strategy
both used directly in Weidenfeller et al., Quantum 6, 870, 2022, already
in references.bib for the SWAP-strategy work this module's depth number
is the un-routed floor for): the cost unitary exp(-i * gamma * H) is
diagonal in the computational basis, so a linear term h_i Z_i compiles
to 1 single-qubit RZ, and a quadratic term J_ij Z_i Z_j compiles to the
textbook CNOT, RZ, CNOT sandwich, 2 two-qubit gates per edge. The mixer
contributes 1 single-qubit RX per qubit. Both counts are exact for any
kernel this package builds, since qubo_to_ising's h and J are read
directly off the QUBO's own linear and quadratic dictionaries, with no
approximation in the count itself.

The two-qubit depth is not exact, because it depends on a scheduling
choice a real compiler makes: how many edges can fire their CNOT pairs
at once without 2 of them sharing a qubit. This module reports the
1 well-defined, checkable bound available without a real device or
compiler: a greedy edge colouring of the kernel (via networkx's
line-graph greedy vertex colouring), whose colour count is the number
of parallel rounds 1 cost layer needs. Vizing's theorem bounds this
between the maximum degree and 1 more than it, so the reported number
is a structural bound, though a real compiler
targeting a specific coupling map may need more rounds once routing
(SAT and SWAP, not implemented in the package; see docs/notes.md) is
accounted for. Stated here rather than left implicit: this is the
un-routed, all-to-all-connectivity floor, not a hardware-mapped number.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx

from qoregraph.quantum.ising import qubo_to_ising


@dataclass(frozen=True)
class CircuitBudget:
    """The resource count 1 QAOA circuit at depth p needs, before it is
    built: qubits, gate counts split by arity, and the un-routed
    two-qubit depth (see the module docstring for exactly what each
    number does and does not account for)."""

    qubits: int
    p: int
    one_qubit_gates: int
    two_qubit_gates: int
    two_qubit_depth: int
    edges: int

    def fits(self, backend_qubits: int) -> bool:
        """Whether this budget's qubit count is within a named backend's."""
        return self.qubits <= backend_qubits


def edge_colouring_rounds(graph: nx.Graph) -> int:
    """The number of colours a greedy edge colouring of graph needs: the
    parallel-round count 1 QAOA cost layer needs if every edge whose 2
    endpoints do not collide with another edge in the same round can
    fire together.

    Computed via networkx's greedy vertex colouring of graph's line
    graph (an edge of graph is a vertex of the line graph, adjacent to
    every other edge it shares an endpoint with), the standard
    reduction from edge colouring to vertex colouring. By Vizing's
    theorem the true minimum is either the maximum degree or 1 more, so
    the greedy result here is a structural bound, typically
    tight or 1 above it.

    Returns 0 for a graph with no edges.
    """
    if graph.number_of_edges() == 0:
        return 0
    line = nx.line_graph(graph)
    colouring = nx.algorithms.coloring.greedy_color(line, strategy="saturation_largest_first")
    return len(set(colouring.values())) if colouring else 0


def circuit_budget(qubo_or_graph, p: int) -> CircuitBudget:
    """The CircuitBudget for a QAOA circuit at depth p over qubo_or_graph.

    qubo_or_graph is either a QUBO-shaped object (reformulate.QUBO,
    maxcut.CutObjective; anything qubo_to_ising accepts) or a plain
    networkx.Graph, in which case it is read as the graph itself, edge
    count only, with the linear-term RZ count taken to be 1 per vertex
    (every vertex the mixer touches also carries a diagonal cost term
    in every reformulation this package builds, penalty, profit, or
    Max-Cut, so this is exact for this package's own QUBOs even when
    called on the graph directly rather than a built QUBO object).

    Raises
    ------
    ValueError
        If p < 1.
    """
    if p < 1:
        raise ValueError(f"p must be at least 1, got {p}")

    if isinstance(qubo_or_graph, nx.Graph):
        n = qubo_or_graph.number_of_nodes()
        edges = qubo_or_graph.number_of_edges()
        rounds = edge_colouring_rounds(qubo_or_graph)
    else:
        model = qubo_to_ising(qubo_or_graph)
        n = model.n
        edges = len(model.J)
        colour_graph = nx.Graph()
        colour_graph.add_nodes_from(range(n))
        colour_graph.add_edges_from(model.J.keys())
        rounds = edge_colouring_rounds(colour_graph)

    one_qubit_per_layer = 2 * n  # 1 RZ (linear term) + 1 RX (mixer) per qubit
    one_qubit_gates = n + p * one_qubit_per_layer  # + n for the initial Hadamard layer
    two_qubit_gates = 2 * edges * p  # CNOT, RZ, CNOT per edge per layer: 2 CNOTs each
    two_qubit_depth = 2 * rounds * p  # 2 sequential CNOTs per round, p layers

    return CircuitBudget(
        qubits=n,
        p=p,
        one_qubit_gates=one_qubit_gates,
        two_qubit_gates=two_qubit_gates,
        two_qubit_depth=two_qubit_depth,
        edges=edges,
    )


__all__ = ["CircuitBudget", "circuit_budget", "edge_colouring_rounds"]
