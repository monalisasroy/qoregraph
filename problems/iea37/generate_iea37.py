"""IEA Wind Task 37 case-study sites as WFLO-MWIS instances: candidate
positions on a 130 m grid clipped to each site's circular boundary,
conflict edges between candidates closer than the case study's minimum
spacing, and a node weight equal to the expected annual power of a
turbine at that position under the case study's own wind rose and wake
model, with the same fixed-coefficient expectation the Mosetti ladder
uses (`../mosetti/generate_mosetti.py`).

Sources, copied beside this file: the Task 37
wind rose (`iea37-windrose.yaml`, 16 bins of 22.5 degrees from north,
frequencies summing to 1, free-stream 9.8 m/s in every bin), the
3.35 MW reference turbine (`iea37-335mw.yaml`: D = 130 m, hub 110 m,
cut-in 4 m/s, rated 9.8 m/s, cut-out 25 m/s, rated power 3.35 MW),
the wake model note (`iea37-wakemodel.pdf`: the simplified Bastankhah
Gaussian deficit of its Eq. (1) and (2) with CT = 8/9 and
ky = 0.0324555, the power curve of its Eq. (4)), and the three site
boundaries (radii 1300, 2000, 3000 m for the 16-, 36-, and 64-turbine
cases, read from the case-study layout files iea37-ex16/36/64.yaml,
whose outermost turbines sit on those circles). Repository:
github.com/byuflowlab/iea37-wflo-casestudies, master, cs1-2/.

Modelling choices, each stated as this module's own:
- Grid spacing 130 m (1 rotor diameter), origin at the site centre,
  a candidate at every grid point with x^2 + y^2 <= R^2. This gives
  317, 744, and 1669 candidates, the counts the wind-farm deck of
  24 August 2026 already prints.
- Conflict rule: the case study's minimum spacing of 2 rotor
  diameters; two candidates conflict when their distance is below
  2 D = 260 m, so a candidate conflicts with its 8 King's-graph
  neighbours (at most 183.8 m away) and not with the axis neighbours
  2 cells away (exactly 260 m, allowed).
- Weight: for each direction bin, rotate into the wind frame (the
  note's Psi), sum over every other candidate strictly upstream the
  Bastankhah deficit times a reference occupancy p equal to the case
  study's turbine count over the candidate count (the Mosetti ladder's
  rule, Grady's 30 of 100 sites, applied to each site; at the ladder's
  own 0.3 the expectation saturates to weight 0 on this larger site),
  combine by linear
  superposition (the Mosetti ladder's convention, the substitution
  that keeps the expected deficit a fixed coefficient rather than a
  function of the chosen set; the case study itself combines deficits
  of a fixed layout in quadrature, which has no expectation in closed
  form under random occupancy), cap the deficit at 1, take the power
  curve at the effective speed, and weight by the bin frequency. The
  weight is in kW; 3350 kW is a candidate with no expected deficit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import networkx as nx
import numpy as np

D_ROTOR = 130.0
HUB_HEIGHT = 110.0
CT = 8.0 / 9.0
KY = 0.0324555
V_FREE = 9.8
V_CUT_IN = 4.0
V_RATED = 9.8
V_CUT_OUT = 25.0
P_RATED_KW = 3350.0
GRID = 130.0
MIN_SPACING = 2.0 * D_ROTOR
TURBINES = {"ex16": 16, "ex36": 36, "ex64": 64}
DIRECTIONS_DEG = [22.5 * i for i in range(16)]
FREQUENCIES = [0.025, 0.024, 0.029, 0.036, 0.063, 0.065, 0.100, 0.122, 0.063, 0.038, 0.039, 0.083, 0.213, 0.046, 0.032, 0.022]
SITES = {"ex16": 1300.0, "ex36": 2000.0, "ex64": 3000.0}


def reference_occupancy(name: str, n_candidates: int) -> float:
    """The case study's own turbine count over the candidate count, the
    same rule as the Mosetti ladder's 0.3 (Grady's 30 turbines of 100
    sites) applied to each site: 16/317, 36/749, 64/1669. At the
    ladder's 0.3 the linear expectation saturates here (a candidate 20
    rotor diameters across the site has about 100 upstream candidates
    and its expected deficit exceeds 1, weight 0), measured before this
    rule was written."""
    return TURBINES[name] / n_candidates


@dataclass(frozen=True)
class Site:
    name: str
    radius: float
    graph: nx.Graph
    xy: np.ndarray


def candidates(radius: float, grid: float = GRID) -> np.ndarray:
    """Grid points inside the circle, row-major from the south-west."""
    k = int(math.floor(radius / grid))
    pts = [(i * grid, j * grid) for j in range(-k, k + 1) for i in range(-k, k + 1) if (i * grid) ** 2 + (j * grid) ** 2 <= radius**2]
    return np.array(pts)


def deficit(dx: float, dy: float) -> float:
    """Eq. (1) and (2) of the wake note: the normalised deficit at a point
    dx downstream and dy across of a turbine, 0 upstream."""
    if dx <= 0:
        return 0.0
    sigma = KY * dx + D_ROTOR / math.sqrt(8.0)
    inside = 1.0 - CT / (8.0 * sigma**2 / D_ROTOR**2)
    if inside < 0:
        inside = 0.0
    return (1.0 - math.sqrt(inside)) * math.exp(-0.5 * (dy / sigma) ** 2)


def power_kw(v: float) -> float:
    """Eq. (4) of the wake note, the 3.35 MW curve."""
    if v < V_CUT_IN or v >= V_CUT_OUT:
        return 0.0
    if v < V_RATED:
        return P_RATED_KW * ((v - V_CUT_IN) / (V_RATED - V_CUT_IN)) ** 3
    return P_RATED_KW


def expected_weights(xy: np.ndarray, occupancy: float) -> np.ndarray:
    n = len(xy)
    weights = np.zeros(n)
    for theta_deg, f in zip(DIRECTIONS_DEG, FREQUENCIES):
        psi = -(math.pi / 2.0 + math.radians(theta_deg))
        xw = xy[:, 0] * math.cos(psi) + xy[:, 1] * math.sin(psi)
        yw = -xy[:, 0] * math.sin(psi) + xy[:, 1] * math.cos(psi)
        for i in range(n):
            dx = xw[i] - xw
            dy = yw[i] - yw
            total = 0.0
            for j in np.nonzero(dx > 0)[0]:
                total += occupancy * deficit(float(dx[j]), float(dy[j]))
            v_eff = V_FREE * (1.0 - min(total, 1.0))
            weights[i] += f * power_kw(v_eff)
    return weights


def build(name: str) -> Site:
    radius = SITES[name]
    xy = candidates(radius)
    g = nx.Graph()
    g.add_nodes_from(range(len(xy)))
    w = expected_weights(xy, reference_occupancy(name, len(xy)))
    for v in range(len(xy)):
        g.nodes[v]["weight"] = float(w[v])
        g.nodes[v]["x"] = float(xy[v, 0])
        g.nodes[v]["y"] = float(xy[v, 1])
    for u in range(len(xy)):
        for v in range(u + 1, len(xy)):
            if np.hypot(*(xy[u] - xy[v])) < MIN_SPACING:
                g.add_edge(u, v)
    return Site(name=name, radius=radius, graph=g, xy=xy)


def write(site: Site, directory) -> None:
    from pathlib import Path

    directory = Path(directory)
    stem = f"iea37_{site.name}_w"
    g = site.graph
    lines = [f"c IEA37 {site.name} site, radius {site.radius:.0f} m, {g.number_of_nodes()} candidates, {g.number_of_edges()} conflicts",
             f"p edge {g.number_of_nodes()} {g.number_of_edges()}"]
    lines += [f"e {u + 1} {v + 1}" for u, v in sorted(g.edges)]
    (directory / f"{stem}.gph").write_text("\n".join(lines) + "\n")
    (directory / f"{stem}.weights.txt").write_text("".join(f"{g.nodes[v]['weight']:.6f}\n" for v in range(g.number_of_nodes())))
    (directory.parent / f"{stem}.toml").write_text(
        f"# IEA37 Task 37 {site.name} site as WFLO-MWIS, radius {site.radius:.0f} m, {g.number_of_nodes()} candidates.\n"
        f"# See problems/iea37/PROVENANCE.md.\nname = \"{stem}\"\nproblem = \"mwis\"\nfile = \"problems/iea37/{stem}.gph\"\n"
        f"weights = \"problems/iea37/{stem}.weights.txt\"\nsolver = \"highs\"\n")


if __name__ == "__main__":
    import sys
    from pathlib import Path

    here = Path(__file__).resolve().parent
    for name in sys.argv[1:] or list(SITES):
        site = build(name)
        write(site, here)
        w = [site.graph.nodes[v]["weight"] for v in site.graph]
        print(f"{name}: {site.graph.number_of_nodes()} candidates, {site.graph.number_of_edges()} conflicts, weight min {min(w):.1f} max {max(w):.1f} kW")
