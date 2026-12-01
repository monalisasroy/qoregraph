"""Wind farm layout optimisation as maximum weight independent set, built
from the Mosetti grid, not from the CATS winner-determination ladder.

Why this file exists. The CATS winner-determination instances in
`problems/wdp/` (bid conflicts, one clique per shared good, a
union-of-cliques graph, density 0.16 to 0.63 on the nine committed
instances) are a methodology testbed, not wind-farm data. The wind-farm
reduction (Nigro 2025; Hancock 2025) gives a different graph: node
weight is the power a turbine would make at a site, an edge joins two
sites closer than the minimum spacing, and the result is a sparse,
bounded-degree geometric grid graph, structurally the opposite of a
union of cliques. This module builds that graph.

Physical grounding, every constant from Mosetti et al. 1994 and the
Jensen/Katic wake model:
D = 40 m rotor diameter, hub 60 m, Ct = 0.88, free-stream U0 = 12 m/s,
onshore wake decay k = 0.075, a 10 x 10 grid of 200 m (= 5D) cells over
2000 m x 2000 m, giving 100 candidate sites, the canonical Mosetti
instance. Smaller n x n grids at the same 200 m cell size are this
module's own finite-size ladder, grounded in the same physical
constants but not themselves a literature-benchmarked size; only 10 x 10
is the primary-source instance.

Two node-weight models, both offered, neither silently assumed:

- `weighted=False`: every site carries the same free-stream power. This
  is the literal reading of "uniform wind, flat terrain" and is exactly
  the simplification in which the diagonal (self) weights are the
  per-site power values, a constant under a uniform free stream. Under this model the MWIS
  reduction is plain (uniform-weight) maximum independent set with a
  cardinality target, and this is the safest, most directly citable
  instance to run first.
- `weighted=True`: a position-dependent baseline, this module's own
  construction, not a reproduction of Nigro's or Hancock's own
  coefficients.
  A single fixed wind direction blows from row 0 toward increasing row
  index. Every site's weight is computed from the EXPECTED wake deficit
  under a reference occupancy probability p on every grid cell strictly
  upwind of it (each upwind cell independently occupied with
  probability p, deficits combined by linear superposition, the
  substitution that makes an independent-set reduction possible at all), through the
  Jensen/Katic formula. p defaults to 0.3, Grady's Case (a) fill
  fraction (30 turbines of 100 sites). A full-occupancy assumption (p = 1) was tried first and
  rejected: at row 9 of a 10 x 10 grid it drives the expected deficit
  past 0.5 (weight down to 12 percent of free-stream at the far row),
  which makes the instance nearly decide itself (fill row 0 and stop)
  rather than posing the spacing-against-yield trade-off the real
  problem poses; p = 0.3 keeps the far-row weight above 60 percent of
  free-stream. This gives a real, row-dependent weight without making
  the weight a function of the actual selection, which is the
  fixed-coefficient form an independent-set QUBO needs. Stated as this
  module's own modelling choice, not a verified literature number.

Adjacency (the spacing constraint): a Chebyshev-distance radius in grid
cells, King's-graph adjacency at radius 1 (no two turbines in the 8
neighbouring cells, the convention of Nigro et al. 2025). At the
200 m = 5D cell size used here, radius 1 excludes the 8 neighbouring
cells, so the closest 2 selectable sites are 2 cells (10D) apart along
an axis and 2*sqrt(2) cells (about 14.1D) apart on a diagonal; radius 2
widens both. This
module treats the radius as a swept study variable rather than a fixed
constant, since at least four
different spacing conventions are in use across quantum wind-farm
layout papers (IEA37 2D, Mosetti/Grady 5D, the 5r-8r industry
rule, Nigro's King's-graph on 100 m cells), and the effect of that
choice on density, kernelisation, and solver quality is a parameter
this study should show rather than fix silently.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import networkx as nx
import numpy as np

D_ROTOR = 40.0          # m, Mosetti rotor diameter
HUB_HEIGHT = 60.0        # m
CT = 0.88                 # thrust coefficient, Mosetti
U0 = 12.0                 # m/s, free-stream speed, Mosetti unidirectional case
K_WAKE_ONSHORE = 0.075
K_WAKE_OFFSHORE = 0.05
CELL_SIZE = 200.0         # m, = 5D, Mosetti grid
POWER_COEFF = 0.3         # P = POWER_COEFF * V**3, Mosetti/Grady approximation


def single_wake_deficit(x_downwind: float, D: float = D_ROTOR, Ct: float = CT, k: float = K_WAKE_ONSHORE) -> float:
    """Jensen/Katic velocity deficit fraction (1 - u/U0) at downwind
    distance x_downwind (metres), for x_downwind > 0. Returns 0.0 for
    x_downwind <= 0 (no wake upwind of the source)."""
    if x_downwind <= 0:
        return 0.0
    return (1.0 - math.sqrt(1.0 - Ct)) * (D / (D + 2.0 * k * x_downwind)) ** 2


def wake_radius(x_downwind: float, D: float = D_ROTOR, k: float = K_WAKE_ONSHORE) -> float:
    return D / 2.0 + k * x_downwind


@dataclass(frozen=True)
class GridInstance:
    graph: nx.Graph
    n_rows: int
    n_cols: int
    cell_size: float
    adjacency_radius: int
    weighted: bool


REFERENCE_OCCUPANCY = 0.3  # Grady Case (a): 30 turbines of 100 Mosetti sites


def mosetti_grid_graph(
    n_rows: int,
    n_cols: int,
    adjacency_radius: int = 1,
    weighted: bool = False,
    cell_size: float = CELL_SIZE,
    D: float = D_ROTOR,
    Ct: float = CT,
    U0_: float = U0,
    k_wake: float = K_WAKE_ONSHORE,
    reference_occupancy: float = REFERENCE_OCCUPANCY,
) -> GridInstance:
    """The Mosetti-grid MWIS instance. Vertex (i, j) is the grid cell at
    row i, column j, flattened to i * n_cols + j. Two vertices are
    joined by an edge iff their Chebyshev distance in cells is at most
    adjacency_radius (King's-graph adjacency at radius 1). Wind, if
    weighted, blows from row 0 toward increasing row.
    """
    g = nx.Graph()
    n = n_rows * n_cols

    def idx(i, j):
        return i * n_cols + j

    g.add_nodes_from(range(n))

    for i in range(n_rows):
        for j in range(n_cols):
            v = idx(i, j)
            if weighted:
                deficit_sq_sum = 0.0
                for i_up in range(i):
                    x = (i - i_up) * cell_size
                    r_w = wake_radius(x, D=D, k=k_wake)
                    for j_up in range(n_cols):
                        lateral = abs(j - j_up) * cell_size
                        if lateral <= r_w:
                            deficit_sq_sum += reference_occupancy * single_wake_deficit(x, D=D, Ct=Ct, k=k_wake)
                # linear superposition (the substitution the source
                # document names as what keeps the reduction an
                # independent-set QUBO): deficits add directly, not in
                # quadrature.
                total_deficit = min(deficit_sq_sum, 1.0)
                v_local = U0_ * (1.0 - total_deficit)
                g.nodes[v]["weight"] = POWER_COEFF * v_local**3
            else:
                g.nodes[v]["weight"] = POWER_COEFF * U0_**3
            g.nodes[v]["row"] = i
            g.nodes[v]["col"] = j

    for i in range(n_rows):
        for j in range(n_cols):
            v = idx(i, j)
            for di in range(-adjacency_radius, adjacency_radius + 1):
                for dj in range(-adjacency_radius, adjacency_radius + 1):
                    if di == 0 and dj == 0:
                        continue
                    ni, nj = i + di, j + dj
                    if 0 <= ni < n_rows and 0 <= nj < n_cols:
                        u = idx(ni, nj)
                        if u > v:
                            g.add_edge(v, u)

    return GridInstance(graph=g, n_rows=n_rows, n_cols=n_cols, cell_size=cell_size,
                         adjacency_radius=adjacency_radius, weighted=weighted)


__all__ = ["mosetti_grid_graph", "single_wake_deficit", "wake_radius", "GridInstance",
           "D_ROTOR", "HUB_HEIGHT", "CT", "U0", "K_WAKE_ONSHORE", "K_WAKE_OFFSHORE", "CELL_SIZE"]
