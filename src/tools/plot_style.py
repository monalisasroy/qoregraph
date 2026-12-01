"""The one and only solver-style dictionary this repository uses.

Every figure this repository produces imports SOLVER_STYLE from here and
nowhere else. Before this module existed, two different files each
carried their own BACKEND_COLOUR dictionary, and they disagreed with
each other for the same solver name; the same backend was blue in one
figure and a different blue in another, which is indistinguishable from
noise to a reader comparing two plots. That is the defect this module
exists to make structurally impossible: there is exactly one dictionary,
every plotting function takes a solver name and looks the style up here,
and no plotting function is allowed to define its own colour.

The assignment rule, stated once, per the user's own specification:

- CLASSICAL solvers (exact or classically-heuristic, no quantum circuit
  anywhere in the call): a colour from the blue / green / violet / navy
  family, a DOTTED line, a SQUARE marker.
- QUANTUM and hybrid solvers (any solver that builds and runs a quantum
  circuit, including a quantum-preconditioned classical stage): a colour
  from the red / pink / orange / yellow family, a SOLID line, a STAR
  marker.

Two further rules that are easy to lose once several figures exist:

- Z-ORDER. Quantum and hybrid results are drawn on top of classical
  results whenever the two would otherwise overlap, so a reader never
  loses a quantum point behind a classical one. Z_ORDER below is the
  single source for this; a plotting function draws in increasing
  Z_ORDER, not in whatever order its data happens to arrive in.
- SYMBOL SIZE encodes a growing sweep parameter (subgraph size k, or
  instance size n) wherever a figure sweeps one, using size_for_value
  below, so the growing axis is legible even in a black-and-white
  printout, not only from the numeric axis label.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Style:
    colour: str
    linestyle: str
    marker: str
    family: str      # "classical" or "quantum"
    zorder: int


# Classical family: blue / green / violet / navy shades, dotted, square.
# Quantum family: red / pink / orange / yellow shades, solid, star.
# zorder: classical solvers at 2.x (drawn first), quantum at 3.x (drawn
# after, hence on top of, any classical series at the same axes).
# Within the quantum family, the three backends in active use in this
# study (qaoa, dcqo, adapt-qaoa) are spread across the full red-to-
# yellow span rather than clustered in one hue, since two near-identical
# reds are exactly the kind of indistinguishable-at-a-glance defect this
# module exists to prevent.
SOLVER_STYLE: dict[str, Style] = {
    # --- classical ---
    "highs":          Style("#1f4e8c", ":", "s", "classical", 2.6),  # navy
    "greedy":         Style("#4a7fb5", ":", "s", "classical", 2.1),  # steel blue
    "greedy-weight":  Style("#2e8b57", ":", "s", "classical", 2.4),  # sea green
    "dwave-tabu":     Style("#6a4c93", ":", "s", "classical", 2.3),  # violet
    "openjij-sa":     Style("#3b8686", ":", "s", "classical", 2.2),  # teal-blue-green
    "openjij-sqa":    Style("#355c7d", ":", "s", "classical", 2.2),  # blue-grey
    "random":         Style("#7c93c3", ":", "s", "classical", 2.0),  # pale blue-violet
    # --- quantum / hybrid ---
    "qaoa":           Style("#e63946", "-", "*", "quantum", 3.4),    # red
    "qaoa-warm":      Style("#ff006e", "-", "*", "quantum", 3.5),    # magenta-pink
    "dcqo":           Style("#f77f00", "-", "*", "quantum", 3.6),    # orange
    "adapt-qaoa":     Style("#ffd60a", "-", "*", "quantum", 3.3),    # yellow
    "qaoa-layerwise": Style("#ff8fa3", "-", "*", "quantum", 3.2),    # light pink
    "qaoa-mps":       Style("#ffb703", "-", "*", "quantum", 3.0),    # amber (MPS variant of qaoa family)
    "paulicorr":      Style("#cc79a7", "-", "P", "quantum", 3.0),    # magenta (Pauli correlation encoding, few qubits)
    "pi-gnn":         Style("#d00000", "-", "*", "quantum", 3.0),    # crimson (GNN-guided, quantum-inspired role)
}


def style_of(backend: str) -> Style:
    if backend not in SOLVER_STYLE:
        raise KeyError(
            f"'{backend}' has no entry in SOLVER_STYLE (src/tools/plot_style.py). "
            "Add it there, in the correct family, before plotting it; do not "
            "invent a colour inline in a figure function."
        )
    return SOLVER_STYLE[backend]


def is_quantum(backend: str) -> bool:
    return style_of(backend).family == "quantum"


def draw_order(backends) -> list[str]:
    """Classical first, quantum last, so quantum series are drawn (and
    therefore rendered on top of) classical series at the same point."""
    return sorted(set(backends), key=lambda b: style_of(b).zorder)


def size_for_value(value: float, vmin: float, vmax: float, smin: float = 30.0, smax: float = 220.0) -> float:
    """Marker size for a growing sweep parameter (k or n), linear in
    value between vmin and vmax. Used wherever a figure sweeps k or n so
    the growing axis reads from symbol size as well as position."""
    if vmax <= vmin:
        return (smin + smax) / 2.0
    fraction = (value - vmin) / (vmax - vmin)
    fraction = min(1.0, max(0.0, fraction))
    return smin + fraction * (smax - smin)


__all__ = ["Style", "SOLVER_STYLE", "style_of", "is_quantum", "draw_order", "size_for_value"]
