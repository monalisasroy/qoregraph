"""Every figure this study needs, rebuilt against one style module
(tools.plot_style) so a solver's colour, line style, marker, and
draw order are identical in every figure in this repository. Nothing
here defines its own colour; everything looks SOLVER_STYLE up.

Six figures:

F1  hybrid_best_vs_classical_full_graph  -- the figure the previous
    session's deliverable did not have. Classical solvers on the whole
    graph, directly, no decomposition (they do not need a qubit budget,
    so forcing one on them was never a fair comparison); the hybrid
    pipeline's BEST cell across every subgraph size k tested, one line
    per quantum backend. This is the actual "is there a story" figure.
    Stated plainly in its own caption: "best across k tested" is an
    optimistic upper bound on the hybrid pipeline (a real run does not
    know in advance which k is best), not a claim that one hybrid run
    reaches this reliably; M3d and M10a below show the same backends'
    full spread across k, not only their best cell.

F2  ratio_against_k_by_instance  -- M3d rebuilt: one panel per instance
    size, ratio against subgraph size k, symbol size growing with k.

F3  finite_size_scaling  -- M10a rebuilt: ratio against instance size n
    at fixed k, symbol size growing with n.

F4  ratio_against_wallclock -- M3b rebuilt: cost against quality, log-x.

F5  repair_loss_by_instance -- M5a's replacement. The original pooled
    every instance size's raw repair-weight-removed into one axis,
    which is not meaningful across a 32x weight-scale range; this
    version reports repair loss as a FRACTION of that instance's own
    certified optimum, one panel per instance size, so the numbers are
    comparable.

F6  classical_full_graph_bar -- the classical-direct-on-full-graph
    numbers on their own, since F1 only shows highs and the ceiling.
"""

from __future__ import annotations

import csv
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt
from tools.plot_style import SOLVER_STYLE, draw_order, size_for_value, style_of

M3_CSV = str(pathlib.Path(__file__).resolve().parents[1] / "results" / "mosetti" / "m3_ladder.csv")
FULL_CSV = str(pathlib.Path(__file__).resolve().parents[1] / "results" / "mosetti" / "classical_full_graph.csv")
OUT_DIR = str(pathlib.Path(__file__).resolve().parents[1] / "results" / "mosetti" / "figures")
LADDER_N = [10, 20, 40, 80, 160, 320]
QUANTUM_BACKENDS = ["qaoa", "dcqo", "adapt-qaoa"]
CLASSICAL_BACKENDS_FULL = ["highs", "greedy", "greedy-weight", "dwave-tabu", "openjij-sa"]


def _save(fig, path, header, lines):
    import pathlib
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    path.with_suffix(".txt").write_text(header.rstrip() + "\n" + "\n".join(lines) + "\n")
    print(f"wrote {path} + {path.with_suffix('.txt').name}")


def _mean(xs):
    return sum(xs) / len(xs)


def load_m3():
    with open(M3_CSV, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "ok" and r["ratio"]]
    for r in rows:
        r["n"] = int(r["vertices"])
        r["k"] = int(r["subgraph_k"])
        r["ratio_f"] = float(r["ratio"])
        r["wall_f"] = float(r["wallclock_seconds"])
    return rows


def load_full():
    with open(FULL_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["n"] = int(r["n"])
        r["ratio_f"] = float(r["ratio"])
    return rows


# ---------------------------------------------------------------- F1 ----
def figure_1_hybrid_best_vs_classical(m3_rows, full_rows):
    fig, ax = plt.subplots(figsize=(8.5, 5.8))
    lines = []

    # classical, full graph, direct: mean ratio per backend per n
    for backend in draw_order(["highs", "greedy-weight"]):
        group = [r for r in full_rows if r["backend"] == backend]
        st = style_of(backend)
        ns = sorted(set(r["n"] for r in group))
        means = [_mean([r["ratio_f"] for r in group if r["n"] == n]) for n in ns]
        sizes = [size_for_value(n, min(LADDER_N), max(LADDER_N)) for n in ns]
        ax.plot(ns, means, linestyle=st.linestyle, color=st.colour, linewidth=1.8, zorder=st.zorder)
        ax.scatter(ns, means, s=sizes, marker=st.marker, color=st.colour,
                    zorder=st.zorder, label=f"{backend} (classical, full graph)", edgecolors="none")
        for n, m in zip(ns, means):
            lines.append(f"classical\t{backend}\tn={n}\tmean_ratio={m:.6f}")

    # hybrid, best across every k tested: one line per quantum backend
    for backend in draw_order(QUANTUM_BACKENDS):
        st = style_of(backend)
        ns_here = sorted(set(r["n"] for r in m3_rows if r["backend"] == backend))
        best_vals = [max(r["ratio_f"] for r in m3_rows if r["backend"] == backend and r["n"] == n) for n in ns_here]
        sizes = [size_for_value(n, min(LADDER_N), max(LADDER_N)) for n in ns_here]
        ax.plot(ns_here, best_vals, linestyle=st.linestyle, color=st.colour, linewidth=2.0, zorder=st.zorder)
        ax.scatter(ns_here, best_vals, s=sizes, marker=st.marker, color=st.colour,
                    zorder=st.zorder, label=f"{backend} (hybrid, best of k tested)", edgecolors="none")
        for n, v in zip(ns_here, best_vals):
            lines.append(f"hybrid_best\t{backend}\tn={n}\tbest_ratio={v:.6f}")

    ax.set_xscale("log", base=2)
    ax.set_xticks(LADDER_N)
    ax.set_xticklabels([str(n) for n in LADDER_N])
    ax.set_xlabel("instance size n (vertices, log scale; marker size also grows with n)")
    ax.set_ylabel("ratio to certified optimum")
    ax.set_title("Hybrid pipeline's best achievable cell vs classical solving the full graph directly")
    ax.set_ylim(0.97, 1.005)
    ax.legend(fontsize=7.5, loc="lower left", ncol=1)
    fig.tight_layout()
    header = "arm\tbackend\tn\tratio"
    _save(fig, f"{OUT_DIR}/F1_hybrid_best_vs_classical_full_graph.png", header, lines)


# ---------------------------------------------------------------- F2 ----
def figure_2_ratio_against_k_by_instance(m3_rows):
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2), sharey=True)
    lines = []
    all_backends = draw_order(set(r["backend"] for r in m3_rows))
    all_k = sorted(set(r["k"] for r in m3_rows))
    for ax, n in zip(axes.flat, LADDER_N):
        sub = [r for r in m3_rows if r["n"] == n]
        for backend in all_backends:
            st = style_of(backend)
            group = [r for r in sub if r["backend"] == backend]
            if not group:
                continue
            ks = sorted(set(r["k"] for r in group))
            means = [_mean([r["ratio_f"] for r in group if r["k"] == k]) for k in ks]
            sizes = [size_for_value(k, min(all_k), max(all_k)) for k in ks]
            ax.plot(ks, means, linestyle=st.linestyle, color=st.colour, linewidth=1.5, zorder=st.zorder)
            ax.scatter(ks, means, s=sizes, marker=st.marker, color=st.colour, zorder=st.zorder,
                        label=backend, edgecolors="none")
            for k, m in zip(ks, means):
                lines.append(f"n={n}\t{backend}\tk={k}\tmean_ratio={m:.6f}")
        ax.set_title(f"n = {n}")
        ax.set_xlabel("subgraph size k (marker size grows with k)")
        ax.set_ylim(0.75, 1.02)
        ax.axhline(1.0, color="#888888", linewidth=0.6, linestyle="-")
    axes[0, 0].set_ylabel("ratio to certified optimum")
    axes[1, 0].set_ylabel("ratio to certified optimum")
    handles, labels = axes[0, -1].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    fig.legend(by_label.values(), by_label.keys(), loc="upper center", ncol=6, fontsize=8,
                bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Ratio against subgraph size k, one panel per instance size (classical: dotted square; quantum: solid star)", y=1.08)
    fig.tight_layout()
    header = "n\tbackend\tk\tmean_ratio"
    _save(fig, f"{OUT_DIR}/F2_ratio_against_k_by_instance.png", header, lines)


# ---------------------------------------------------------------- F3 ----
def figure_3_finite_size_scaling(m3_rows, k_fixed):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    lines = []
    for backend in draw_order(set(r["backend"] for r in m3_rows)):
        st = style_of(backend)
        group = [r for r in m3_rows if r["backend"] == backend and r["k"] == k_fixed]
        if not group:
            continue
        ns = sorted(set(r["n"] for r in group))
        means = [_mean([r["ratio_f"] for r in group if r["n"] == n]) for n in ns]
        sizes = [size_for_value(n, min(LADDER_N), max(LADDER_N)) for n in ns]
        ax.plot(ns, means, linestyle=st.linestyle, color=st.colour, linewidth=1.8, zorder=st.zorder)
        ax.scatter(ns, means, s=sizes, marker=st.marker, color=st.colour, zorder=st.zorder,
                    label=backend, edgecolors="none")
        for n, m in zip(ns, means):
            lines.append(f"{backend}\tn={n}\tmean_ratio={m:.6f}")
    ax.set_xscale("log", base=2)
    ax.set_xticks(LADDER_N)
    ax.set_xticklabels([str(n) for n in LADDER_N])
    ax.set_xlabel("instance size n (vertices, log scale; marker size also grows with n)")
    ax.set_ylabel(f"ratio to certified optimum, k = {k_fixed} held fixed")
    ax.set_title(f"Finite-size scaling at fixed subgraph size k = {k_fixed}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    header = f"backend\tn\tmean_ratio\t(k_fixed={k_fixed})"
    _save(fig, f"{OUT_DIR}/F3_finite_size_scaling_k{k_fixed}.png", header, lines)


# ---------------------------------------------------------------- F4 ----
def figure_4_ratio_against_wallclock(m3_rows):
    fig, ax = plt.subplots(figsize=(8.5, 5.8))
    lines = []
    for backend in draw_order(set(r["backend"] for r in m3_rows)):
        st = style_of(backend)
        group = [r for r in m3_rows if r["backend"] == backend]
        xs = [r["wall_f"] for r in group]
        ys = [r["ratio_f"] for r in group]
        ax.scatter(xs, ys, s=45, marker=st.marker, color=st.colour, zorder=st.zorder,
                    label=backend, edgecolors="none", alpha=0.85)
        for x, y in zip(xs, ys):
            lines.append(f"{backend}\twallclock_s={x:.4f}\tratio={y:.6f}")
    ax.set_xscale("log")
    ax.set_xlabel("wall-clock seconds (log scale)")
    ax.set_ylabel("ratio to certified optimum")
    ax.set_title("Quality against cost, every cell (classical: dotted-square family; quantum: solid-star family)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    header = "backend\twallclock_s\tratio"
    _save(fig, f"{OUT_DIR}/F4_ratio_against_wallclock.png", header, lines)


# ---------------------------------------------------------------- F5 ----
def figure_5_repair_loss_by_instance(m3_rows):
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2), sharey=True)
    lines = []
    for ax, n in zip(axes.flat, LADDER_N):
        sub = [r for r in m3_rows if r["n"] == n]
        opt_vals = [float(r["certified_optimum"]) for r in sub if r.get("certified_optimum")]
        optimum = opt_vals[0] if opt_vals else None
        for backend in draw_order(set(r["backend"] for r in sub)):
            st = style_of(backend)
            group = [r for r in sub if r["backend"] == backend]
            ks, fracs = [], []
            for r in group:
                pre = r.get("repair_pre_weight")
                post = r.get("repair_post_weight")
                if not pre or not post or not optimum:
                    continue
                loss_fraction = (float(post) - float(pre)) / optimum
                ks.append(r["k"])
                fracs.append(loss_fraction)
            if not ks:
                continue
            order = sorted(range(len(ks)), key=lambda i: ks[i])
            ks = [ks[i] for i in order]
            fracs = [fracs[i] for i in order]
            ax.plot(ks, fracs, linestyle=st.linestyle, color=st.colour, linewidth=1.4, zorder=st.zorder)
            ax.scatter(ks, fracs, s=40, marker=st.marker, color=st.colour, zorder=st.zorder,
                        label=backend, edgecolors="none")
            for k, fr in zip(ks, fracs):
                lines.append(f"n={n}\t{backend}\tk={k}\trepair_delta_fraction_of_optimum={fr:.6f}")
        ax.axhline(0.0, color="#888888", linewidth=0.6)
        ax.set_title(f"n = {n}")
        ax.set_xlabel("subgraph size k")
    axes[0, 0].set_ylabel("repair delta / certified optimum")
    axes[1, 0].set_ylabel("repair delta / certified optimum")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    fig.legend(by_label.values(), by_label.keys(), loc="upper center", ncol=6, fontsize=8,
                bbox_to_anchor=(0.5, 1.05))
    fig.suptitle("Repair delta as a fraction of that instance's own certified optimum (comparable across sizes)", y=1.1)
    fig.tight_layout()
    header = "n\tbackend\tk\trepair_delta_fraction_of_optimum"
    _save(fig, f"{OUT_DIR}/F5_repair_loss_by_instance.png", header, lines)


# ---------------------------------------------------------------- F6 ----
def figure_6_classical_full_graph_bar(full_rows):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    lines = []
    backends = draw_order(set(r["backend"] for r in full_rows))
    width = 0.15
    import numpy as np
    x = np.arange(len(LADDER_N))
    for i, backend in enumerate(backends):
        st = style_of(backend)
        vals = []
        for n in LADDER_N:
            group = [r for r in full_rows if r["backend"] == backend and r["n"] == n]
            vals.append(_mean([r["ratio_f"] for r in group]) if group else 0.0)
        ax.bar(x + i * width, vals, width, color=st.colour, label=backend,
                hatch="//" if st.family == "classical" else None, zorder=st.zorder)
        for n, v in zip(LADDER_N, vals):
            lines.append(f"{backend}\tn={n}\tmean_ratio={v:.6f}")
    ax.set_xticks(x + width * (len(backends) - 1) / 2)
    ax.set_xticklabels([str(n) for n in LADDER_N])
    ax.set_xlabel("instance size n (vertices)")
    ax.set_ylabel("ratio to certified optimum")
    ax.set_ylim(0.9, 1.01)
    ax.set_title("Classical solvers, full graph, no decomposition")
    ax.legend(fontsize=8)
    fig.tight_layout()
    header = "backend\tn\tmean_ratio"
    _save(fig, f"{OUT_DIR}/F6_classical_full_graph_bar.png", header, lines)


def main():
    m3_rows = load_m3()
    full_rows = load_full()
    figure_1_hybrid_best_vs_classical(m3_rows, full_rows)
    figure_2_ratio_against_k_by_instance(m3_rows)
    figure_3_finite_size_scaling(m3_rows, k_fixed=16)
    figure_3_finite_size_scaling(m3_rows, k_fixed=8)
    figure_4_ratio_against_wallclock(m3_rows)
    figure_5_repair_loss_by_instance(m3_rows)
    figure_6_classical_full_graph_bar(full_rows)


if __name__ == "__main__":
    main()
