"""Synthetic graph ensembles, for testing the pipeline where no downloaded
instance is required.

Two ensembles are implemented in this version: Erdos-Renyi G(n, p), the
null model with no planted structure, and the random d-regular graph
under the configuration model, the fixed-degree ensemble Dupont's
preconditioning work and the depth-one greedy-equivalence result both use
as their test family. Every other ensemble named in the design
documents, the stochastic block model and the LFR benchmark for planted
communities, the hierarchical and fractal self-similar families, the
planted-clique ensemble, and the unit-disk family, belongs to the
finite-size-scaling and community-structure study left as later
work, not to this classical scaffold, and is left out
rather than added ungrounded.

Every generator takes an explicit seed and returns a plain networkx.Graph
with no node or edge weight set, the unweighted case other modules read
as the weight-uniform special case.
"""

from __future__ import annotations

import networkx as nx


def erdos_renyi(n: int, p: float, seed: int) -> nx.Graph:
    """G(n, p): each of the n choose 2 possible edges present independently with probability p.

    Parameters
    ----------
    n : int
        Vertex count, at least 1.
    p : float
        Edge probability, in [0, 1].
    seed : int
        Random seed; the same seed and parameters reproduce the same graph.

    Raises
    ------
    ValueError
        If n is below 1 or p is outside [0, 1].
    """
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must lie in [0, 1], got {p}")
    graph = nx.gnp_random_graph(n, p, seed=seed)
    graph.graph["ensemble"] = "erdos_renyi"
    graph.graph["parameters"] = {"n": n, "p": p, "seed": seed}
    return graph


def random_regular(n: int, d: int, seed: int) -> nx.Graph:
    """A uniformly random d-regular graph on n vertices, configuration model.

    Parameters
    ----------
    n : int
        Vertex count.
    d : int
        Common degree, at least 0 and less than n.
    seed : int
        Random seed.

    Raises
    ------
    ValueError
        If n times d is odd, since no simple graph then has every vertex
        at degree d, or if d is negative or not less than n.
    """
    if d < 0:
        raise ValueError(f"d must be non-negative, got {d}")
    if d >= n:
        raise ValueError(f"d must be less than n, got d={d}, n={n}")
    if (n * d) % 2 != 0:
        raise ValueError(f"n * d must be even for a simple d-regular graph, got n={n}, d={d}")
    graph = nx.random_regular_graph(d, n, seed=seed)
    graph.graph["ensemble"] = "random_regular"
    graph.graph["parameters"] = {"n": n, "d": d, "seed": seed}
    return graph


ENSEMBLES = {
    "erdos_renyi": erdos_renyi,
    "random_regular": random_regular,
}
