"""Every figure the calculation plan names, each with its paired data file.

Two conventions hold across every figure, so a reader who has seen one can
read the next without the legend. Colour encodes the solver family, the
physics axis: classical exact is grey, the classical heuristics are amber,
the statevector circuits are blue, the counterdiabatic route is dark red, and
the matrix-product-state route is green. Line style encodes the numerics axis:
depth 1 is solid and depth 5 is dashed. The marker is constant.

Every function writes a ``.png`` and a ``.txt`` of the same stem, because a
figure without its numbers cannot be checked.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BACKEND_COLOUR = {
    "highs": "#4d4d4d",
    "greedy-weight": "#f2a65a",
    "greedy": "#f2a65a",
    "dwave-tabu": "#b07d3a",
    "random": "#c0c0c0",
    "qaoa": "#0072B2",
    "qaoa-layerwise": "#4a9fd8",
    "adapt-qaoa": "#6a5acd",
    "dcqo": "#993333",
    "qaoa-mps": "#009E73",
    "paulicorr": "#CC79A7",
}
SELECTOR_COLOUR = {
    "weight-dense": "#0072B2",
    "weight-biased": "#993333",
    "edge-sparse": "#009E73",
    "community": "#f2a65a",
    # louvain-community is study/run_study.py's own selector (the largest
    # community that fits the round's k-cap, inside its bespoke
    # per-round-instrumented divide-and-conquer loop), a different
    # mechanism from qoregraph.preconditioning.subgraphs.divide_by_community
    # ("community" above, whole communities, no k-cap, run.py's --split
    # community): kept as its own colour rather than merged, since the 2
    # scripts that produce these labels are not the same experiment.
    "louvain-community": "#cc79a7",
}
FAMILY_COLOUR = {
    "louvain": "#0072B2",
    "greedy-modularity": "#009E73",
    "light-cone": "#993333",
}
GATE_FRONTIER = 770
STATEVECTOR_WALL = 22


def _save(fig, path, lines):
    """Write the figure and its paired data file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    path.with_suffix(".txt").write_text("\n".join(lines) + "\n")
    return path


def plot_recursion_depth(rows, path):
    """M1a: recursion depth against cap, one line per instance."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    lines = ["instance\tfamily\tcap\tdepth\tpatches\tlargest"]
    by_instance = {}
    for row in rows:
        if row["family"] != "louvain":
            continue
        by_instance.setdefault(row["instance"], []).append(row)
    for name, group in sorted(by_instance.items()):
        group = sorted(group, key=lambda r: r["cap"])
        ax.plot(
            [r["cap"] for r in group],
            [r["depth"] for r in group],
            marker="o",
            label=name,
            linewidth=1.4,
        )
    for row in rows:
        lines.append(
            f"{row['instance']}\t{row['family']}\t{row['cap']}\t{row['depth']}\t"
            f"{row['patches']}\t{row['largest']}"
        )
    ax.axvline(STATEVECTOR_WALL, color="#4d4d4d", linestyle=":", linewidth=1.2)
    ax.set_xlabel("qubit cap (vertices)")
    ax.set_ylabel("recursion depth")
    ax.set_title("M1a  recursion depth against qubit cap, Louvain family")
    ax.legend(fontsize=7, ncol=2)
    return _save(fig, path, lines)


def plot_patch_sizes(rows, path):
    """M1b: patch-size distribution per cap, single hue by lightness."""
    caps = sorted({r["cap"] for r in rows})
    fig, ax = plt.subplots(figsize=(7, 4.5))
    lines = ["cap\tpatch_vertices"]
    data, labels = [], []
    for i, cap in enumerate(caps):
        sizes = [
            piece
            for row in rows
            if row["cap"] == cap and row["family"] == "louvain"
            for piece in row["sizes"]
        ]
        data.append(sizes or [0])
        labels.append(str(cap))
        for size in sizes:
            lines.append(f"{cap}\t{size}")
        del i
    parts = ax.boxplot(data, tick_labels=labels, patch_artist=True)
    for i, box in enumerate(parts["boxes"]):
        box.set_facecolor(plt.cm.Blues(0.3 + 0.55 * i / max(1, len(caps) - 1)))
    ax.axhline(STATEVECTOR_WALL, color="#993333", linestyle="--", linewidth=1.2)
    ax.set_xlabel("qubit cap (vertices)")
    ax.set_ylabel("patch size (vertices)")
    ax.set_title("M1b  patch-size distribution per cap, Louvain family")
    return _save(fig, path, lines)


def plot_gates_against_cap(rows, path):
    """M1c: two-qubit gates per cost layer against cap, with the 770-gate rule."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    lines = ["family\tcap\tmedian_edges\tmax_edges"]
    for family in sorted({r["family"] for r in rows}):
        group = sorted(
            [r for r in rows if r["family"] == family], key=lambda r: r["cap"]
        )
        caps = sorted({r["cap"] for r in group})
        median = [
            _mean([r["median_edges"] for r in group if r["cap"] == c]) for c in caps
        ]
        largest = [max(r["max_edges"] for r in group if r["cap"] == c) for c in caps]
        colour = FAMILY_COLOUR.get(family, "#4d4d4d")
        ax.plot(caps, median, marker="o", color=colour, linewidth=1.6, label=f"{family} median")
        ax.plot(caps, largest, marker="o", color=colour, linewidth=1.6, linestyle="--",
                label=f"{family} largest")
        for c, m, x in zip(caps, median, largest):
            lines.append(f"{family}\t{c}\t{m:.1f}\t{x}")
    ax.axhline(GATE_FRONTIER, color="#4d4d4d", linestyle=":", linewidth=1.4)
    ax.annotate("770-gate frontier", (0.02, GATE_FRONTIER), xycoords=("axes fraction", "data"),
                fontsize=8, va="bottom", color="#4d4d4d")
    ax.set_xlabel("qubit cap (vertices)")
    ax.set_ylabel("two-qubit gates per cost layer")
    ax.set_title("M1c  two-qubit gates per cost layer against qubit cap")
    ax.legend(fontsize=7)
    return _save(fig, path, lines)


def plot_ratio_against_k(records, path, xkey="subgraph_k", title="M3a  ratio against subgraph size"):
    """M3a: ratio against subgraph size, one series per backend, seeds as points."""
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    lines = [f"backend\tdepth\t{xkey}\tmean_ratio\tn_seeds"]
    for backend in sorted({r["backend"] for r in records}):
        for depth in sorted({r.get("depth", 1) for r in records if r["backend"] == backend}):
            group = [
                r for r in records if r["backend"] == backend and r.get("depth", 1) == depth
            ]
            xs = sorted({float(r[xkey]) for r in group})
            means = [_mean([float(r["ratio"]) for r in group if float(r[xkey]) == x]) for x in xs]
            counts = [len([r for r in group if float(r[xkey]) == x]) for x in xs]
            ax.plot(
                xs,
                means,
                marker="o",
                color=BACKEND_COLOUR.get(backend, "#4d4d4d"),
                linestyle="--" if int(depth) >= 5 else "-",
                linewidth=1.6,
                label=f"{backend} p={int(depth)}",
            )
            for r in group:
                ax.plot(float(r[xkey]), float(r["ratio"]), marker=".", markersize=3,
                        color=BACKEND_COLOUR.get(backend, "#4d4d4d"), alpha=0.35)
            for x, m, c in zip(xs, means, counts):
                lines.append(f"{backend}\t{int(depth)}\t{x:g}\t{m:.4f}\t{c}")
    if xkey == "subgraph_k":
        ax.axvline(STATEVECTOR_WALL, color="#4d4d4d", linestyle=":", linewidth=1.2)
    if xkey in ("wallclock_seconds", "two_qubit_gates_per_layer"):
        ax.set_xscale("log")
    ax.set_xlabel({"subgraph_k": "subgraph size k (vertices)",
                   "wallclock_seconds": "wall-clock seconds",
                   "two_qubit_gates_per_layer": "two-qubit gates per cost layer"}.get(xkey, xkey))
    ax.set_ylabel("ratio to the certified optimum")
    ax.set_title(title)
    ax.legend(fontsize=7, ncol=2)
    return _save(fig, path, lines)


def plot_selector(records, path):
    """M4a: mean ratio against cap, one series per selector, gates as marker size."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    lines = ["selector\tcap\tmean_ratio\tmean_gates\twins"]
    caps = sorted({int(float(r["subgraph_k"])) for r in records})
    for selector in sorted({r["selector"] for r in records}):
        group = [r for r in records if r["selector"] == selector]
        means, gates = [], []
        for cap in caps:
            cells = [r for r in group if int(float(r["subgraph_k"])) == cap]
            means.append(_mean([float(r["ratio"]) for r in cells]))
            gates.append(_mean([float(r["two_qubit_gates_per_layer"]) for r in cells]))
        colour = SELECTOR_COLOUR.get(selector, "#4d4d4d")
        ax.plot(caps, means, color=colour, linewidth=1.6, label=selector)
        sizes = [20 + 180 * g / max(gates + [1]) for g in gates]
        ax.scatter(caps, means, s=sizes, color=colour, alpha=0.6)
        for cap, m, g in zip(caps, means, gates):
            lines.append(f"{selector}\t{cap}\t{m:.4f}\t{g:.1f}\t")
    ax.set_xlabel("qubit cap (vertices)")
    ax.set_ylabel("mean ratio to the certified optimum")
    ax.set_title("M4a  selection against cap, marker size is gates per cost layer")
    ax.legend(fontsize=8)
    return _save(fig, path, lines)


def plot_penalty(records, path):
    """Cal-1a: decoded ratio against the penalty multiplier c, one series per backend."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    lines = ["backend\tschedule\tc\tmean_ratio\tfeasible_fraction"]
    for backend in sorted({r["backend"] for r in records}):
        for schedule in sorted({r["schedule_setting"] for r in records if r["backend"] == backend}):
            group = [
                r for r in records
                if r["backend"] == backend and r["schedule_setting"] == schedule
            ]
            cs = sorted({float(r["penalty_c"]) for r in group})
            means = [_mean([float(r["ratio"]) for r in group if float(r["penalty_c"]) == c])
                     for c in cs]
            ax.plot(cs, means, marker="o",
                    color=BACKEND_COLOUR.get(backend, "#4d4d4d"),
                    linestyle="--" if schedule == "instance-set" else "-",
                    linewidth=1.6, label=f"{backend} {schedule}")
            for c, m in zip(cs, means):
                feas = _mean([float(r["feasible"]) for r in group if float(r["penalty_c"]) == c])
                lines.append(f"{backend}\t{schedule}\t{c:g}\t{m:.4f}\t{feas:.3f}")
    ax.set_xscale("log")
    ax.set_xlabel("penalty multiplier c in lambda = c max_i w_i")
    ax.set_ylabel("decoded ratio to the certified optimum")
    ax.set_title("Cal-1a  decoded ratio against the penalty multiplier")
    ax.legend(fontsize=7)
    return _save(fig, path, lines)


def plot_repair_loss(records, path):
    """M5a: repair loss against subgraph size, classical arms drawn at zero."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    lines = ["backend\tsubgraph_k\tmean_repair_loss"]
    for backend in sorted({r["backend"] for r in records}):
        group = [r for r in records if r["backend"] == backend]
        ks = sorted({float(r["subgraph_k"]) for r in group})
        loss = [
            _mean([
                float(r["repair_pre_weight"]) - float(r["repair_post_weight"])
                for r in group if float(r["subgraph_k"]) == k
            ])
            for k in ks
        ]
        ax.plot(ks, loss, marker="o", color=BACKEND_COLOUR.get(backend, "#4d4d4d"),
                linewidth=1.6, label=backend)
        for k, value in zip(ks, loss):
            lines.append(f"{backend}\t{k:g}\t{value:.6f}")
    ax.axhline(0.0, color="#4d4d4d", linewidth=1.0)
    ax.set_xlabel("subgraph size k (vertices)")
    ax.set_ylabel("weight removed by repair")
    ax.set_title("M5a  repair loss against subgraph size")
    ax.legend(fontsize=7, ncol=2)
    return _save(fig, path, lines)


def plot_gates_against_k(records, path):
    """M9a: two-qubit gates against subgraph size, with the 770-gate rule."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    lines = ["backend\tdepth\tsubgraph_k\tmean_gates_per_layer\tmean_gates_total"]
    for backend in sorted({r["backend"] for r in records}):
        group = [r for r in records if r["backend"] == backend]
        ks = sorted({float(r["subgraph_k"]) for r in group})
        per_layer = [
            _mean([float(r["two_qubit_gates_per_layer"]) for r in group
                   if float(r["subgraph_k"]) == k]) for k in ks
        ]
        total = [
            _mean([float(r["two_qubit_gates_total"]) for r in group
                   if float(r["subgraph_k"]) == k]) for k in ks
        ]
        depth = sorted({int(float(r.get("depth") or 1)) for r in group})[0]
        ax.plot(ks, total, marker="o", color=BACKEND_COLOUR.get(backend, "#4d4d4d"),
                linestyle="--" if depth >= 5 else "-", linewidth=1.6,
                label=f"{backend} p={depth}")
        for k, a, b in zip(ks, per_layer, total):
            lines.append(f"{backend}\t{depth}\t{k:g}\t{a:.1f}\t{b:.1f}")
    ax.axhline(GATE_FRONTIER, color="#4d4d4d", linestyle=":", linewidth=1.4)
    ax.set_yscale("log")
    ax.set_xlabel("subgraph size k (vertices)")
    ax.set_ylabel("two-qubit gates at the run's depth")
    ax.set_title("M9a  two-qubit gate cost against subgraph size")
    ax.legend(fontsize=7, ncol=2)
    return _save(fig, path, lines)


def _mean(values):
    """Arithmetic mean, 0.0 when empty."""
    values = [v for v in values if v == v]
    return sum(values) / len(values) if values else 0.0
