"""Max-Cut kernelisation: the reduce stage this engine did not have before.

Max-Cut's own objective is already unconstrained, so nothing here is a
feasibility argument the way the independent-set family's rules are;
every rule below instead certifies that a subset of vertices can be
removed from the graph without changing the maximum cut's value,
provided a stated contribution is added back and the removed vertices
are placed by a stated rule once the kernel is solved. Both rules
implemented here are Ferizovic, Hespe, Lamm, Mnich, Schulz, and
Strash's own (arXiv:1905.10902), restricted to unweighted graphs, the
form in which each is stated and proved in that paper; a weighted
generalisation of either (their Rule 1w=c, Rule 3w=c, or Rule 6) is a
further, separate rule this module does not implement.

Rule 1, clique subsumption. Where a vertex v's closed neighbourhood
N[v] induces a clique S with at most ceil(|S| / 2) external vertices
(a vertex of S with a neighbour outside S), the internal vertices of S
can be removed, adding beta(K_|S|) = floor(|S| / 2) * ceil(|S| / 2) to
the cut value unconditionally: the paper's own proof fixes the
external vertices' side and shows the internal ones can always be
distributed to balance the two sides of S regardless of that fixed
assignment, since there are always at least floor(|S| / 2) of them.
This one rule already subsumes 3 special cases this package otherwise
names separately: an isolated vertex (|S| = 1, contribution 0), an
isolated edge (|S| = 2, both endpoints internal, contribution 1), and
a pendant vertex (|S| = 2, the non-pendant endpoint external because
it has a further neighbour, contribution 1, the leaf always cut
against its one neighbour).

Rule 2, induced 3-path compression. Where (a', a, b, b') is an induced
path with deg(a) = deg(b) = 2, a and b can be removed and replaced by
a direct edge {a', b'}, adding 2 to the cut value: the paper's own
proof shows a maximum cut of the 4-vertex path always cuts exactly 2
of its 3 edges when a' and b' land on the same side, and all 3 when
they land on opposite sides, with the kernel's own edge {a', b'}
already counting 1 of those either way, so a fixed +2 closes the gap
regardless of how a' and b' are eventually assigned.

Both rules are applied to a fixpoint, each recorded in one ordered
operation log so reconstruct_max_cut_side can undo them in exactly the
reverse of the order they fired, the same discipline
reduction/reduce.py's own fold log follows for the independent-set
family.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import networkx as nx

from qoregraph.graphs import is_clique


@dataclass(frozen=True)
class CliqueOp:
    """One Rule 1 application: internal removed from a clique whose
    remaining members are external, staying in the kernel."""

    internal: tuple
    external: tuple


@dataclass(frozen=True)
class PathOp:
    """One Rule 2 application: a and b removed from the induced path
    (left, a, b, right), left and right joined by a direct edge."""

    a: object
    b: object
    left: object
    right: object


@dataclass
class MaxCutKernelisationResult:
    """The outcome of reducing one graph for Max-Cut.

    contribution is the total value Rule 1 and Rule 2 add back once the
    kernel is solved; operations holds every application, clique and
    path alike, in the exact order applied, so reconstruction undoes
    them in reverse.
    """

    kernel: nx.Graph
    contribution: float = 0.0
    operations: list = field(default_factory=list)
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


def _beta_complete(size: int) -> float:
    """beta(K_size), the maximum cut of a complete graph on size vertices."""
    return float((size // 2) * ((size + 1) // 2))


def _apply_clique_rule(kernel: nx.Graph, operations: list) -> float:
    """1 scan applying Rule 1 everywhere it fires; returns the
    contribution added this scan (0.0 if the rule did not fire).

    G' removes every edge of E(G[S]), not only the internal vertices:
    deleting the internal vertices already strips every edge touching
    one of them, and an edge between 2 external members of S (both
    staying in the kernel) is stripped explicitly here, because that
    edge's own contribution to the cut is already counted inside
    beta(K_|S|) and leaving it in the kernel double-counts it the
    moment a later clique containing the same external vertex fires.
    Exhaustive brute-force verification on a 4-vertex
    counterexample shows the difference.
    """
    added = 0.0
    for v in list(kernel.nodes()):
        if v not in kernel:
            continue  # removed by an earlier application in this same scan
        closed = frozenset(kernel.neighbors(v)) | {v}
        if not is_clique(kernel, closed):
            continue
        size = len(closed)
        external = frozenset(
            u for u in closed if any(w not in closed for w in kernel.neighbors(u))
        )
        internal = closed - external
        if not internal:
            continue  # every member already has a neighbour outside S; nothing to remove
        if len(external) > (size + 1) // 2:
            continue  # the external-count bound the proof requires
        operations.append(CliqueOp(internal=tuple(internal), external=tuple(external)))
        kernel.remove_nodes_from(internal)
        for u, w in itertools.combinations(external, 2):
            if kernel.has_edge(u, w):
                kernel.remove_edge(u, w)
        added += _beta_complete(size)
    return added


def _apply_path_rule(kernel: nx.Graph, operations: list) -> float:
    """1 scan applying Rule 2 everywhere it fires; returns the
    contribution added this scan (0.0 if the rule did not fire)."""
    added = 0.0
    for a in list(kernel.nodes()):
        if a not in kernel or kernel.degree(a) != 2:
            continue
        left, b = tuple(kernel.neighbors(a))
        if b not in kernel or kernel.degree(b) != 2:
            left, b = b, left
            if kernel.degree(b) != 2:
                continue
        candidates = tuple(kernel.neighbors(b))
        right = candidates[0] if candidates[0] != a else candidates[1]
        # An induced path needs 4 distinct vertices and no edge beyond the
        # 3 the path itself carries; deg(a) = deg(b) = 2 already rules out
        # every extra edge touching a or b, so the only remaining check is
        # left != right and left not already adjacent to right.
        if len({a, b, left, right}) != 4:
            continue
        if kernel.has_edge(left, right):
            continue
        operations.append(PathOp(a=a, b=b, left=left, right=right))
        kernel.remove_nodes_from((a, b))
        kernel.add_edge(left, right)
        added += 2.0
    return added


def reduce_max_cut(graph: nx.Graph) -> MaxCutKernelisationResult:
    """Reduce graph for Max-Cut by Rule 1 and Rule 2, to a fixpoint.

    Restricted to unweighted graphs (every edge weight 1.0, checked by
    qoregraph.graphs.is_weighted), the form both rules are stated and
    proved for; a weighted instance is returned unreduced, with
    contribution 0.0 and an empty operation log, rather than silently
    misapplying an unweighted rule to a weighted objective. The input
    graph is not mutated; the kernel is a working copy.
    """
    from qoregraph.graphs import is_weighted

    kernel = graph.copy()
    n_before_reduction = kernel.number_of_nodes()
    if is_weighted(kernel, "edge"):
        return MaxCutKernelisationResult(kernel=kernel, n_before_reduction=n_before_reduction)

    operations: list = []
    contribution = 0.0
    changed = True
    while changed:
        changed = False
        gained = _apply_clique_rule(kernel, operations)
        if gained:
            contribution += gained
            changed = True
        gained = _apply_path_rule(kernel, operations)
        if gained:
            contribution += gained
            changed = True

    return MaxCutKernelisationResult(
        kernel=kernel, contribution=contribution, operations=operations, n_before_reduction=n_before_reduction
    )


def reconstruct_max_cut_side(kernel_side, result: MaxCutKernelisationResult) -> frozenset:
    """Expand a cut side chosen on the kernel back to the original graph.

    Processes operations in reverse of application order. A clique
    operation balances its internal vertices against the already-fixed
    side of its external vertices (assign each internal vertex, in
    turn, to whichever side currently holds fewer members of the
    clique, which the rule's own proof shows always reaches the
    balance a maximum cut of a clique needs). A path operation reads
    the side of left and right, both already fixed since the operation
    that follows chronologically (undone first here) never removes
    them, and places a and b by the rule's own 2 cases: same side,
    place a opposite and b with left; opposite sides, place a with
    right and b with left.
    """
    side = set(kernel_side)
    for op in reversed(result.operations):
        if isinstance(op, CliqueOp):
            counts = [0, 0]
            for u in op.external:
                counts[0 if u in side else 1] += 1
            for u in op.internal:
                target = 0 if counts[0] <= counts[1] else 1
                if target == 0:
                    side.add(u)
                else:
                    side.discard(u)
                counts[target] += 1
        else:
            left_in = op.left in side
            right_in = op.right in side
            if left_in == right_in:
                # Same side: a opposite left, b with left.
                if left_in:
                    side.discard(op.a)
                    side.add(op.b)
                else:
                    side.add(op.a)
                    side.discard(op.b)
            else:
                # Opposite sides: a with right, b with left.
                if right_in:
                    side.add(op.a)
                else:
                    side.discard(op.a)
                if left_in:
                    side.add(op.b)
                else:
                    side.discard(op.b)
    return frozenset(side)


__all__ = [
    "CliqueOp",
    "MaxCutKernelisationResult",
    "PathOp",
    "reconstruct_max_cut_side",
    "reduce_max_cut",
]
