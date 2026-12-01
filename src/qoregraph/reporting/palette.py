"""One colour dictionary for every figure this package draws.

Each colour is assigned to exactly one purpose, stated beside it, and is
never borrowed for a second purpose in any figure. A plotting call site
imports the named constant for the quantity it is drawing and never
writes a colour string of its own; a new quantity that fits no row below
gets a new named row here, in the same change that first draws it. This
mirrors the house presentation rule that a palette is a dictionary to
look up, so a reader who has seen 1
figure can read the next one without a legend for the recurring roles.

Variants of the same role use shades of that role's base colour, never a
new hue, so a figure showing 2 pipeline arms side by side reads as 2
versions of 1 thing rather than 2 unrelated things.
"""

from __future__ import annotations

# Canvas. The dark theme every figure shares, so figures from different
# subcommands sit together in one document without restyling.
COLOUR_BACKGROUND = "#1a1a2e"
COLOUR_TEXT = "#eaeaea"

# The reduce stage. Teal marks a quantity the kernelisation stage
# produced or a pipeline arm that ran it: the reduction fraction, the
# reduce-stage time segment, and the with-reduction arm of an ablation.
COLOUR_REDUCTION = "#4ecdc4"

# The residual kernel. Coral marks what reduction could not resolve:
# kernel sizes and kernel-scoped quantities.
COLOUR_KERNEL = "#ff6b6b"

# The unreduced arm. Grey marks the ablation arm that skipped the reduce
# stage, the before side of the with-and-without comparison. It reads as
# neutral on purpose, so the teal arm carries the package's own claim.
COLOUR_UNREDUCED = "#8d93ab"

# The solve stage. Indigo marks the kernel-solve time segment and any
# quantity owned by the solver backend itself rather than by reduction
# or repair.
COLOUR_SOLVE = "#5b6ee1"

# The repair stage. Amber marks the repair-to-feasibility time segment.
COLOUR_REPAIR = "#f2a65a"
# The wind field of a wind-farm figure: the free stream and its tracer
# particles, and the speed deficit inside a turbine wake.
COLOUR_WIND = "#a9def9"
COLOUR_WAKE = "#c77dff"

__all__ = [
    "COLOUR_BACKGROUND",
    "COLOUR_KERNEL",
    "COLOUR_REDUCTION",
    "COLOUR_REPAIR",
    "COLOUR_SOLVE",
    "COLOUR_TEXT",
    "COLOUR_UNREDUCED",
    "COLOUR_WAKE",
    "COLOUR_WIND",
]
