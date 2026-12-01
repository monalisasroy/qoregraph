"""Classical solvers, on the full graph, directly. No decomposition.

The previous session's classical-arm data ran every backend, including
the classical ones, through the identical divide-and-conquer loop the
quantum backends need (because they have a qubit budget the full graph
exceeds). That was useful for isolating decomposition's own effect (and
it is why section 3 of the last findings document could show HiGHS
losing to greedy-weight under decomposition), but it is not the number
that answers "does the hybrid pipeline beat classical": classical
solvers do not need a qubit budget, so forcing them through the same
window is an unnecessary handicap that was never applied to what
classical can do. This script is the missing comparator: every
classical backend, solving the whole graph in one call, exactly as it
would be used in practice.
"""

from __future__ import annotations

import csv
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from qoregraph.graphs import is_independent_set
from qoregraph.problems.instances import load_problem
from qoregraph.reduction.reformulate import penalty_qubo
from qoregraph.reduction.repair import repair_to_independent_set
from qoregraph.solvers.baselines import greedy_independent_set, greedy_weight_independent_set, highs_max_independent_set
from qoregraph.solvers.dwave_tabu import dwave_tabu_solve
from qoregraph.solvers.openjij_solver import openjij_anneal
from tools.metrics import approximation_ratio

INSTANCES = ["wflo_rect_10_w", "wflo_rect_20_w", "wflo_rect_40_w",
             "wflo_rect_80_w", "wflo_rect_160_w", "wflo_rect_320_w"]
SEEDS = [1, 2, 3]
OUT_CSV = str(pathlib.Path(__file__).resolve().parents[1] / "results" / "mosetti" / "classical_full_graph.csv")


def scored(g, chosen):
    chosen = set(v for v in chosen if v in g)
    repaired = repair_to_independent_set(g, chosen)
    return sum(g.nodes[v]["weight"] for v in repaired)


def main():
    rows = []
    for name in INSTANCES:
        inst = load_problem(f"problems/mosetti/{name}.toml")
        g = inst.build_graph()
        n = g.number_of_nodes()
        t0 = time.perf_counter()
        optimum = sum(g.nodes[v]["weight"] for v in highs_max_independent_set(g))
        t_highs = time.perf_counter() - t0
        rows.append({"instance": name, "n": n, "backend": "highs", "seed": 1,
                      "value": optimum, "ratio": 1.0, "wallclock_s": round(t_highs, 6)})

        t0 = time.perf_counter()
        v = scored(g, greedy_independent_set(g))
        rows.append({"instance": name, "n": n, "backend": "greedy", "seed": 1,
                      "value": v, "ratio": approximation_ratio(v, optimum),
                      "wallclock_s": round(time.perf_counter() - t0, 6)})

        t0 = time.perf_counter()
        v = scored(g, greedy_weight_independent_set(g))
        rows.append({"instance": name, "n": n, "backend": "greedy-weight", "seed": 1,
                      "value": v, "ratio": approximation_ratio(v, optimum),
                      "wallclock_s": round(time.perf_counter() - t0, 6)})

        qubo = penalty_qubo(g)
        for seed in SEEDS:
            t0 = time.perf_counter()
            v = scored(g, dwave_tabu_solve(qubo, seed=seed).chosen)
            rows.append({"instance": name, "n": n, "backend": "dwave-tabu", "seed": seed,
                          "value": v, "ratio": approximation_ratio(v, optimum),
                          "wallclock_s": round(time.perf_counter() - t0, 6)})

            t0 = time.perf_counter()
            v = scored(g, openjij_anneal(qubo, method="SA", seed=seed).chosen)
            rows.append({"instance": name, "n": n, "backend": "openjij-sa", "seed": seed,
                          "value": v, "ratio": approximation_ratio(v, optimum),
                          "wallclock_s": round(time.perf_counter() - t0, 6)})

        print(f"{name}: n={n} optimum={optimum:.4f} "
              f"greedy={rows[-8]['ratio']:.4f} greedy-weight={rows[-7]['ratio']:.4f} done")

    pathlib.Path(OUT_CSV).parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {len(rows)} rows to {OUT_CSV}")


if __name__ == "__main__":
    main()
