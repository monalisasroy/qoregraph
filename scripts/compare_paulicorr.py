"""The Pauli-correlation-encoding comparison on the wind-farm ladder: every
backend through the same shared entries, at the same qubit budget, with
per-stage wall-clock, one CSV row per cell, resumable.

Run from the repository root:

    python3 scripts/compare_paulicorr.py --budgets 4 8 12 16 --seeds 1 2 3
    python3 scripts/compare_paulicorr.py --instances mosetti/wflo_rect_20_w --budgets 16

Arms, per instance and qubit budget k:
  paulicorr-full     the encoding on the whole graph within k qubits
                     (solvers/dispatch.solve_independent_set, no window)
  qaoa-community     qaoa through divide_by_community at budget k
  dcqo-community     dcqo through divide_by_community at budget k (needs the DCQO modules)
  paulicorr-community  the encoding through the same community loop at k
  highs, greedy-weight   the classical arms on the full graph
Every arm passes through repair_to_independent_set and check_solution;
the reference is HiGHS on the full graph. A cell a backend refuses
(SolverBudgetError) is recorded with status skip and the message, and
the run continues. Stochastic arms run once per seed; deterministic
arms once, marked so.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from qoregraph.check import check_solution  # noqa: E402
from qoregraph.graphs import total_node_weight  # noqa: E402
from qoregraph.preconditioning.subgraphs import divide_by_community  # noqa: E402
from qoregraph.problems.instances import load_problem, problem_paths  # noqa: E402
from qoregraph.reduction.repair import repair_to_independent_set  # noqa: E402
from qoregraph.solvers.baselines import highs_max_independent_set  # noqa: E402
from qoregraph.solvers.circuit_backend import SolverBudgetError  # noqa: E402
from qoregraph.problems.classes import DCQO_AVAILABLE  # noqa: E402
from qoregraph.solvers.dispatch import DETERMINISTIC_SOLVERS, solve_independent_set  # noqa: E402

FIELDS = ["instance", "vertices", "edges", "budget", "arm", "backend", "route", "seed", "status", "value",
          "reference", "ratio", "feasible", "t_solve", "t_repair", "t_total", "message"]
ARMS = [("paulicorr-full", "paulicorr", "full"), ("qaoa-community", "qaoa", "community"),
        ("dcqo-community", "dcqo", "community"), ("paulicorr-community", "paulicorr", "community"),
        ("highs", "highs", "full"), ("greedy-weight", "greedy-weight", "full")]
ARMS = [arm for arm in ARMS if DCQO_AVAILABLE or arm[1] != "dcqo"]
DEFAULT_INSTANCES = [f"mosetti/wflo_rect_{n}_w" for n in (10, 20, 40, 80, 160, 320)]


def done(path):
    if not path.exists():
        return set()
    with open(path) as fh:
        return {(r["instance"], r["budget"], r["arm"], r["seed"]) for r in csv.DictReader(fh)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances", nargs="+", default=DEFAULT_INSTANCES)
    ap.add_argument("--budgets", nargs="+", type=int, default=[4, 8, 12, 16])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--arms", nargs="+", default=[a for a, _, _ in ARMS])
    ap.add_argument("--output", default="results/compare_paulicorr.csv")
    args = ap.parse_args(argv)
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    seen = done(out)
    new_file = not out.exists()
    fh = open(out, "a", newline="")
    writer = csv.DictWriter(fh, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()
    for path in problem_paths(args.instances, str(ROOT / "problems")):
        inst = load_problem(path)
        graph = inst.build_graph()
        reference = total_node_weight(graph, highs_max_independent_set(graph))
        for budget in args.budgets:
            for arm, backend, route in ARMS:
                if arm not in args.arms:
                    continue
                seeds = [args.seeds[0]] if backend in DETERMINISTIC_SOLVERS else args.seeds
                for seed in seeds:
                    key = (inst.name, str(budget), arm, str(seed))
                    if key in seen:
                        continue
                    row = {"instance": inst.name, "vertices": graph.number_of_nodes(), "edges": graph.number_of_edges(),
                           "budget": budget, "arm": arm, "backend": backend, "route": route, "seed": seed,
                           "reference": reference, "message": ""}
                    t0 = time.perf_counter()
                    try:
                        if route == "community":
                            raw = divide_by_community(graph, backend, seed=seed, qubit_budget=budget)
                        else:
                            raw = solve_independent_set(graph, backend, seed=seed, qubit_budget=budget)
                        t1 = time.perf_counter()
                        repaired = repair_to_independent_set(graph, raw)
                        t2 = time.perf_counter()
                        value = total_node_weight(graph, repaired)
                        t_solve, t_repair = round(t1 - t0, 3), round(t2 - t1, 3)
                        row.update(status="ok", value=value, ratio=round(value / reference, 6),
                                   feasible=check_solution(graph, "mwis", repaired).feasible,
                                   t_solve=t_solve, t_repair=t_repair, t_total=round(t_solve + t_repair, 3))
                    except SolverBudgetError as exc:
                        row.update(status="skip", value="", ratio="", feasible="", t_solve="", t_repair="",
                                   t_total=round(time.perf_counter() - t0, 3), message=str(exc)[:160])
                    writer.writerow(row)
                    fh.flush()
                    print(f"{inst.name} k={budget} {arm} seed={seed}: {row['status']} value={row.get('value', '')} ratio={row.get('ratio', '')} t={row['t_total']}s", flush=True)
    fh.close()


if __name__ == "__main__":
    main()
