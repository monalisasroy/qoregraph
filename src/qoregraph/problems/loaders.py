"""Loading graphs from external instance files.

One format is implemented: the DIMACS ascii graph format used by the
second DIMACS challenge clique and independent-set instances (comment
lines starting with c, one p edge line giving the vertex and edge
count, then one e line per edge, 1-indexed, an optional 4th token
giving that edge's own weight). This is the format of the DIMACS and
BHOSLIB families, extended
with the optional weight token, since no committed
instance from those families carries one and every 1 already on disk
stays valid and behaves identically without it.

QOBLIB's own instance format is not implemented here. The design
documents describe QOBLIB's MIS instances by name and by their source
(git.zib.de), not by a documented file grammar, and no real file
was available to check a parser against, so writing one
now would be guessing at a format rather than reading it; that gap is
stated in docs/notes.md rather than filled with an unverified guess.
Network Repository's.mtx format is the same kind of gap, for the same
reason.

A loaded graph is 0-indexed internally, matching every generator in
this package; the 1-indexing DIMACS files use on disk is translated at
the boundary, in this module, and nowhere else.
"""

from __future__ import annotations

import math
import pathlib

import networkx as nx

from qoregraph.graphs import DEFAULT_WEIGHT


def load_dimacs_graph(path) -> nx.Graph:
    """Parse a DIMACS ascii graph file into a 0-indexed graph.

    Parameters
    ----------
    path : str or pathlib.Path
        A file with a "p edge n m" line and 1 "e u v" or "e u v w" line
        per edge. The weight token is optional per line, not a
        file-wide switch: "e u v" (3 tokens) leaves the edge at
        graphs.DEFAULT_WEIGHT (1.0), the behaviour every gph file
        written before this weight support existed already has, so
        every 1 of them stays valid and behaves identically, checked
        directly against the full committed instance set rather than
        assumed from the parser's own logic; "e u v w" (4 tokens)
        assigns w as that edge's own weight. A file may mix both forms
        line by line, which no committed instance currently does, but
        which nothing here forbids.

    Raises
    ------
    ValueError
        If no "p edge" line is present, if an edge line is malformed
        (not 3 or 4 tokens) or references a vertex outside [1, n], if
        a 4th-token weight is not a finite positive number, or if the
        number of edge lines does not match the count the p line
        declares.
    """
    path = pathlib.Path(path)
    text = path.read_text(encoding="utf-8")

    declared_n: int | None = None
    declared_m: int | None = None
    edges: list[tuple[int, int, float]] = []

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("c"):
            continue
        tokens = line.split()
        if tokens[0] == "p":
            if len(tokens) != 4 or tokens[1] != "edge":
                raise ValueError(
                    f"{path}:{lineno}: expected 'p edge <n> <m>', got {raw_line!r}"
                )
            try:
                declared_n, declared_m = int(tokens[2]), int(tokens[3])
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno}: non-integer vertex or edge count") from exc
        elif tokens[0] == "e":
            if declared_n is None:
                raise ValueError(f"{path}:{lineno}: edge line appears before the p line")
            if len(tokens) not in (3, 4):
                raise ValueError(f"{path}:{lineno}: expected 'e <u> <v>' or 'e <u> <v> <w>', got {raw_line!r}")
            try:
                u, v = int(tokens[1]), int(tokens[2])
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno}: non-integer endpoint") from exc
            if not (1 <= u <= declared_n) or not (1 <= v <= declared_n):
                raise ValueError(
                    f"{path}:{lineno}: endpoint out of range [1, {declared_n}]: {u}, {v}"
                )
            if len(tokens) == 4:
                try:
                    weight = float(tokens[3])
                except ValueError as exc:
                    raise ValueError(f"{path}:{lineno}: non-numeric edge weight {tokens[3]!r}") from exc
                if not math.isfinite(weight) or weight <= 0:
                    raise ValueError(
                        f"{path}:{lineno}: edge weight must be a finite positive number, got {tokens[3]!r}"
                    )
            else:
                weight = DEFAULT_WEIGHT
            edges.append((u, v, weight))
        else:
            raise ValueError(f"{path}:{lineno}: unrecognised line type {tokens[0]!r}")

    if declared_n is None:
        raise ValueError(f"{path}: no 'p edge <n> <m>' line found")
    if declared_m is not None and len(edges) != declared_m:
        raise ValueError(
            f"{path}: p line declares {declared_m} edges, file has {len(edges)}"
        )

    graph = nx.Graph()
    graph.add_nodes_from(range(declared_n))  # 0-indexed internally
    for u, v, weight in edges:
        graph.add_edge(u - 1, v - 1, weight=weight)
    return graph


__all__ = ["load_dimacs_graph"]


def load_npy_adjacency(path) -> nx.Graph:
    """Load a graph from a.npy dense adjacency (or weighted adjacency)
    matrix: square, symmetric, zero diagonal, non-negative entries; a
    nonzero entry W[i, j] becomes an edge (i, j) with weight W[i, j],
    and vertices are the row indices 0..n-1. Validation happens here,
    at the boundary, in the same spirit as the TOML loader: a malformed
    matrix is rejected with the offending property named, never patched
    silently.

    Raises
    ------
    ValueError
        If the array is not a square 2-dimensional matrix, is not
        symmetric, carries a nonzero diagonal, or carries a negative
        entry.
    """
    import numpy as np

    matrix = np.load(path)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"adjacency must be a square 2-dimensional matrix, got shape {matrix.shape}")
    if not np.allclose(matrix, matrix.T):
        raise ValueError("adjacency must be symmetric")
    if not np.allclose(np.diag(matrix), 0.0):
        raise ValueError("adjacency must carry a zero diagonal (no self-loops)")
    if (matrix < 0).any():
        raise ValueError("adjacency must be non-negative")
    graph = nx.Graph()
    n = matrix.shape[0]
    graph.add_nodes_from(range(n))
    rows, cols = np.nonzero(np.triu(matrix, k=1))
    for i, j in zip(rows.tolist(), cols.tolist()):
        graph.add_edge(i, j, weight=float(matrix[i, j]))
    return graph
