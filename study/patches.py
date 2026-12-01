"""Decomposition against the qubit cap: the three families of calculation M1.

Louvain and greedy modularity partition the vertex set; the light-cone family
gives one overlapping patch per edge. Every family is then split recursively
until no patch exceeds the cap, so a cap is a hard contract rather than a
target, and the recursion depth is reported because it is the quantity that
says how far a community had to be cut to fit.
"""

import networkx as nx

from qoregraph.preconditioning.patch import (
    greedy_modularity_patches,
    light_cone_patches,
    louvain_patches,
    patch_coverage,
    patch_efficiency,
)

FAMILIES = ("louvain", "greedy-modularity", "light-cone")
CAPS = (14, 22, 30, 40, 50, 60)


def _split(graph, nodes, cap, seed, family):
    """Split a node set until every piece fits the cap; return pieces and depth."""
    patches, depth = [], 0
    frontier = [(set(nodes), 0)]
    while frontier:
        current, level = frontier.pop()
        depth = max(depth, level)
        if len(current) <= cap:
            patches.append(current)
            continue
        sub = graph.subgraph(current)
        if family == "greedy-modularity":
            parts = list(nx.community.greedy_modularity_communities(sub))
        else:
            parts = list(nx.community.louvain_communities(sub, seed=seed))
        if len(parts) <= 1:
            ordered = sorted(current, key=repr)
            for i in range(0, len(ordered), cap):
                patches.append(set(ordered[i : i + cap]))
            continue
        for part in parts:
            frontier.append((set(part), level + 1))
    return patches, depth


def decompose(graph, cap, family="louvain", seed=1):
    """Patches of at most cap vertices, and the recursion depth that produced them.

    Args:
        graph: The graph to decompose.
        cap: The qubit cap, in vertices.
        family: One of FAMILIES.
        seed: Seed for the Louvain family.

    Returns:
        A pair of the patch list and the recursion depth.

    Raises:
        ValueError: If family is not one of FAMILIES.
    """
    if family not in FAMILIES:
        msg = f"family must be one of {FAMILIES}, got {family!r}"
        raise ValueError(msg)
    if family == "louvain":
        top = louvain_patches(graph, seed=seed)
    elif family == "greedy-modularity":
        top = greedy_modularity_patches(graph)
    else:
        top = light_cone_patches(graph, radius=1)

    patches, depth = [], 0
    for part in top:
        pieces, level = _split(graph, set(part), cap, seed, family)
        patches.extend(pieces)
        depth = max(depth, level + (1 if level or len(part) > cap else 0))
    return patches, depth


def inventory(graph, patches):
    """Per-patch vertex count, induced edge count, coverage, and efficiency."""
    rows = [
        {
            "vertices": len(patch),
            "induced_edges": graph.subgraph(patch).number_of_edges(),
        }
        for patch in patches
    ]
    return {
        "patches": len(patches),
        "largest": max((r["vertices"] for r in rows), default=0),
        "median_edges": _median([r["induced_edges"] for r in rows]),
        "max_edges": max((r["induced_edges"] for r in rows), default=0),
        "coverage": patch_coverage(graph, patches),
        "efficiency": patch_efficiency(graph, patches),
        "rows": rows,
    }


def _median(values):
    """Median of a list, 0.0 when empty."""
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0
