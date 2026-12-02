"""Draw the equal-budget wind-farm comparison from its CSV: median ratio to
HiGHS per arm against qubit budget, one panel per instance, interquartile
range as the error bar, and a Markdown table of the same numbers with the
median solve seconds, so every number on the figure is in the table.

    python3 scripts/plot_compare_paulicorr.py --csv results/compare_paulicorr.csv
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from tools.plot_style import style_of  # noqa: E402

ARM_STYLE = {"paulicorr-full": "paulicorr", "paulicorr-community": "paulicorr", "qaoa-community": "qaoa",
             "dcqo-community": "dcqo", "highs": "highs", "greedy-weight": "greedy-weight"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default="results/compare_paulicorr.csv")
    args = ap.parse_args(argv)
    rows = list(csv.DictReader(open(ROOT / args.csv)))
    cells = defaultdict(list)
    times = defaultdict(list)
    skipped = defaultdict(int)
    for r in rows:
        key = (r["instance"], int(r["budget"]), r["arm"])
        if r["status"] == "ok":
            cells[key].append(float(r["ratio"]))
            times[key].append(float(r["t_solve"]))
        else:
            skipped[key] += 1
    instances = sorted({k[0] for k in cells} | {k[0] for k in skipped}, key=lambda s: int(s.split("_")[2]))
    budgets = sorted({k[1] for k in cells} | {k[1] for k in skipped})
    arms = [a for a in ARM_STYLE if any(k[2] == a for k in cells)]
    fig, axes = plt.subplots(1, len(instances), figsize=(3.2 * len(instances), 3.4), sharey=True)
    axes = [axes] if len(instances) == 1 else list(axes)
    lines = ["| instance | budget | arm | runs | median ratio | IQR | median solve s | skipped |", "|---|---|---|---|---|---|---|---|"]
    for ax, inst in zip(axes, instances):
        for arm in arms:
            xs, ys, lo, hi = [], [], [], []
            for b in budgets:
                vals = cells.get((inst, b, arm), [])
                if vals:
                    q = statistics.quantiles(vals, n=4) if len(vals) > 1 else [vals[0]] * 3
                    xs.append(b)
                    ys.append(statistics.median(vals))
                    lo.append(ys[-1] - q[0])
                    hi.append(q[2] - ys[-1])
                    lines.append(f"| {inst} | {b} | {arm} | {len(vals)} | {ys[-1]:.4f} | {q[2] - q[0]:.4f} | {statistics.median(times[(inst, b, arm)]):.1f} | {skipped.get((inst, b, arm), 0)} |")
                elif skipped.get((inst, b, arm)):
                    lines.append(f"| {inst} | {b} | {arm} | 0 | | | | {skipped[(inst, b, arm)]} |")
            if xs:
                st = style_of(ARM_STYLE[arm])
                ax.errorbar(xs, ys, yerr=[lo, hi], label=arm, color=st.colour, marker=st.marker,
                            linestyle="--" if arm.endswith("community") else "-", capsize=3)
        ax.set_title(inst.replace("wflo_rect_", "N = ").replace("_w", ""))
        ax.set_xlabel("qubit budget")
        ax.set_xticks(budgets)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("ratio to HiGHS (median, IQR)")
    axes[-1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    figdir = ROOT / "results" / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figdir / "compare_paulicorr_ratio.png", dpi=150)
    (ROOT / "results" / "compare_paulicorr_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
