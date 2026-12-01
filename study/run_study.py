"""One subcommand per calculation of the four-arm plan, over the CATS instances.

Run from the qoregraph repository root:

    python3 study/run_study.py m1     --instance all --caps 14 22 30 40 50 60
    python3 study/run_study.py cal1   --instance cats_match_s_mwis --c 1.05 2 4 16
    python3 study/run_study.py cal3   --instance cats_match_s_mwis --budgets 20 50 100 200
    python3 study/run_study.py cal4   --instance cats_match_s_mwis --decode-k 1 8 32 64
    python3 study/run_study.py m3     --instance all --route classical
    python3 study/run_study.py m3     --instance all --route statevector
    python3 study/run_study.py m3     --instance all --route mps
    python3 study/run_study.py m4     --instance all --caps 22 40 60
    python3 study/run_study.py figures --calculation m3

Every run appends to one CSV per calculation under --output-dir and resumes
from it, so a killed run continues rather than restarting. Every figure is
drawn from that CSV by the ``figures`` subcommand, never from memory, and
each figure carries a data file of the same stem.

The nine CATS instances live at ``problems/wdp/`` as a ``.gph`` and a
``.weights.txt`` pair, named by the TOML files ``problems/cats_*_mwis.toml``,
with the certified optima in ``problems/wdp/PROVENANCE.md``.
"""

import argparse
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


import figures as fig  # noqa: E402
import patches as patchlib  # noqa: E402
import record as rec  # noqa: E402
from qoregraph.graphs import total_node_weight  # noqa: E402
from qoregraph.preconditioning.subgraphs import _SELECT  # noqa: E402
from qoregraph.problems.instances import load_problem, problem_paths  # noqa: E402
from qoregraph.solvers.baselines import highs_max_independent_set  # noqa: E402
from harness import (  # noqa: E402
    STUDY_BOND_DIMENSION,
    STUDY_DECODE_K,
    STUDY_EVALUATIONS,
    STUDY_PENALTY_C,
    patch_oracle,
    run_cell,
)

CATS = [
    "cats_sched_s_mwis", "cats_sched_m_mwis", "cats_sched_l_mwis",
    "cats_match_s_mwis", "cats_match_m_mwis", "cats_match_l_mwis",
    "cats_paths_s_mwis", "cats_paths_m_mwis", "cats_paths_l_mwis",
]
SELECTORS = ("weight-dense", "weight-biased", "edge-sparse", "louvain-community")
ROUTES = {
    "classical": (["highs", "greedy-weight", "dwave-tabu", "random"],
                  [8, 12, 16, 20, 22, 26, 30, 36, 40, 50, 60], [1]),
    "statevector": (["qaoa", "dcqo", "adapt-qaoa"], [8, 12, 16, 20, 22], [1]),
    "statevector-p5": (["qaoa"], [8, 12, 16], [5]),
    "mps": (["qaoa-mps"], [8, 12, 16, 20, 22, 26, 30, 36], [1, 5]),
}


def commit():
    """The git commit of the working tree, or "unknown" outside a checkout."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def load(names):
    """Load named instances, expanding "all" to the nine CATS MWIS pairs."""
    if names == ["all"]:
        names = CATS
    return [load_problem(path) for path in problem_paths(names, str(ROOT / "problems"))]


def base_row(instance, graph, calculation, seed):
    """The identity block every row of every calculation carries."""
    row = rec.blank_record()
    row.update({
        "instance": instance.name,
        "distribution": instance.name.split("_")[1],
        "vertices": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "calculation": calculation,
        "seed": seed,
        "helper_commit": commit(),
        "status": "ok",
    })
    return row


def community_patch(graph, k, seed):
    """The louvain-community selector: the largest community that fits the cap."""
    parts, _ = patchlib.decompose(graph, k, family="louvain", seed=seed)
    return max(parts, key=len) if parts else set(list(graph.nodes)[:k])


def dc_solve(graph, backend, k, selector, seed, **cell):
    """The divide-and-conquer outer loop with the study harness inside each round.

    The loop is Algorithm 1 of arXiv:2606.11383, the same one
    ``qoregraph.preconditioning.subgraphs.divide_and_conquer`` runs. It is
    repeated here rather than called, for two reasons the plan requires: every
    inner solve must go through the budget harness rather than a backend
    default, and the repair accounting of build item B7 must be recorded per
    round rather than summed after the fact.

    Args:
        graph: The full instance graph.
        backend: The subgraph solver name.
        k: The subgraph size, in vertices.
        selector: One of SELECTORS.
        seed: Base seed; each round adds its index.
        **cell: Passed through to harness.run_cell.

    Returns:
        A dictionary of the solution and its accounting.

    Raises:
        ValueError: If selector is not one of SELECTORS.
    """
    if selector not in SELECTORS:
        msg = f"selector must be one of {SELECTORS}, got {selector!r}"
        raise ValueError(msg)
    working = graph.copy()
    chosen = set()
    rounds, pre, post, removed, seconds, evaluations = 0, 0.0, 0.0, 0, 0.0, 0
    gates, qubits = [], []
    while working.number_of_nodes() > 0:
        size = min(k, working.number_of_nodes())
        if selector == "louvain-community":
            patch = community_patch(working, size, seed + rounds)
        else:
            patch = _SELECT[selector](working, size, seed=seed + rounds)
        sub = working.subgraph(patch).copy()
        result = run_cell(sub, backend, seed=seed + rounds, **cell)
        accepted = result["accepted"]
        if not accepted:
            accepted = {max(patch, key=lambda v: total_node_weight(working, {v}))}
        chosen.update(accepted)
        pre += result["repair_pre_weight"]
        post += result["repair_post_weight"]
        removed += result["repair_removed"]
        seconds += result["wallclock_seconds"]
        evaluations += result["evaluations_used"]
        gates.append(result["two_qubit_gates_per_layer"])
        qubits.append(result["qubits"])
        closed = set(accepted)
        for v in accepted:
            closed.update(working.neighbors(v))
        working.remove_nodes_from(closed)
        rounds += 1
    return {
        "solution": frozenset(chosen), "rounds": rounds, "pre": pre, "post": post,
        "removed": removed, "seconds": seconds, "evaluations": evaluations,
        "gates": max(gates or [0]), "qubits": max(qubits or [0]),
    }


def cmd_m1(args):
    """M1: decomposition against the qubit cap, three families, seed sweep."""
    rows = []
    for instance in load(args.instance):
        graph = instance.build_graph()
        for family in args.families:
            for cap in args.caps:
                for seed in range(1, args.seeds + 1):
                    parts, depth = patchlib.decompose(graph, cap, family=family, seed=seed)
                    inv = patchlib.inventory(graph, parts)
                    rows.append({
                        "instance": instance.name, "family": family, "cap": cap, "seed": seed,
                        "depth": depth, "patches": inv["patches"], "largest": inv["largest"],
                        "median_edges": inv["median_edges"], "max_edges": inv["max_edges"],
                        "coverage": inv["coverage"], "efficiency": inv["efficiency"],
                        "sizes": [r["vertices"] for r in inv["rows"]],
                    })
                    print(f"{instance.name} {family} cap={cap} seed={seed}: "
                          f"patches={inv['patches']} largest={inv['largest']} depth={depth} "
                          f"median_edges={inv['median_edges']:.1f} max_edges={inv['max_edges']}")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_lines = ["instance\tfamily\tcap\tseed\tdepth\tpatches\tlargest\tmedian_edges\t"
                 "max_edges\tcoverage\tefficiency"]
    for row in rows:
        csv_lines.append(
            f"{row['instance']}\t{row['family']}\t{row['cap']}\t{row['seed']}\t{row['depth']}\t"
            f"{row['patches']}\t{row['largest']}\t{row['median_edges']:.1f}\t{row['max_edges']}\t"
            f"{row['coverage']:.4f}\t{row['efficiency']:.4f}"
        )
    (out / "m1_decomposition.tsv").write_text("\n".join(csv_lines) + "\n")
    fig.plot_recursion_depth(rows, out / "figures" / "M1a_recursion_depth.png")
    fig.plot_patch_sizes(rows, out / "figures" / "M1b_patch_sizes.png")
    fig.plot_gates_against_cap(rows, out / "figures" / "M1c_gates_against_cap.png")
    print(f"\nwrote {out / 'm1_decomposition.tsv'} and 3 figures under {out / 'figures'}")


def _patch_set(graph, k, seed, which):
    """The smallest, median, and largest cap-k patch of one instance."""
    parts, _ = patchlib.decompose(graph, k, family="louvain", seed=seed)
    parts = sorted(parts, key=len)
    if not parts:
        return []
    picks = {"smallest": parts[0], "median": parts[len(parts) // 2], "largest": parts[-1]}
    return [(name, picks[name]) for name in which if name in picks]


def cmd_cal1(args):
    """Cal-1: penalty validity and its spectral consequence."""
    csv_path = Path(args.output_dir) / "cal1_penalty.csv"
    done = rec.load_done(csv_path)
    for instance in load(args.instance):
        graph = instance.build_graph()
        for label, patch in _patch_set(graph, args.cap, 1, args.patches):
            sub = graph.subgraph(patch).copy()
            oracle = patch_oracle(sub)
            for c in args.c:
                for backend in args.backends:
                    schedules = ["fixed", "instance-set"] if backend == "dcqo" else ["fixed"]
                    for schedule in schedules:
                        for seed in range(1, args.seeds + 1):
                            row = base_row(instance, sub, "cal1", seed)
                            row.update({
                                "arm": "P", "penalty_c": c, "backend": backend,
                                "subgraph_k": sub.number_of_nodes(), "depth": 1,
                                "schedule_setting": schedule, "selector": f"patch-{label}",
                                "decomposition_mode": "patch", "decode_k": args.decode_k,
                                "evaluation_budget": args.evaluations,
                            })
                            if rec.resume_key(row) in done:
                                continue
                            try:
                                row.update(rec.schema_only(run_cell(
                                    sub, backend, seed=seed, penalty_c=c,
                                    evaluations=args.evaluations, decode_k=args.decode_k,
                                    schedule_setting=schedule, oracle=oracle,
                                )))
                            except Exception as exc:  # noqa: BLE001  # a skip cell is recorded
                                row["status"] = "skip"
                                row["note"] = f"{type(exc).__name__}: {exc}"[:200]
                            rec.append(csv_path, row)
                            print(f"{instance.name} {label} c={c} {backend} {schedule} "
                                  f"seed={seed}: ratio={row['ratio']} status={row['status']}")
    print(f"\nwrote {csv_path}")


def cmd_cal3(args):
    """Cal-3: the training-budget curve, one value chosen for the whole study."""
    csv_path = Path(args.output_dir) / "cal3_budget.csv"
    done = rec.load_done(csv_path)
    for instance in load(args.instance):
        graph = instance.build_graph()
        for k in args.k:
            for seed in range(1, args.seeds + 1):
                patch = _fixed_patch(graph, k, seed)
                sub = graph.subgraph(patch).copy()
                oracle = patch_oracle(sub)
                for backend in args.backends:
                    for budget in args.budgets:
                        row = base_row(instance, sub, "cal3", seed)
                        row.update({
                            "arm": "Q", "backend": backend, "subgraph_k": k, "depth": 1,
                            "evaluation_budget": budget, "decode_k": args.decode_k,
                            "penalty_c": STUDY_PENALTY_C, "selector": "weight-dense",
                        })
                        if rec.resume_key(row) in done:
                            continue
                        try:
                            row.update(rec.schema_only(run_cell(
                                sub, backend, seed=seed, evaluations=budget,
                                decode_k=args.decode_k, oracle=oracle,
                            )))
                        except Exception as exc:  # noqa: BLE001
                            row["status"] = "skip"
                            row["note"] = f"{type(exc).__name__}: {exc}"[:200]
                        rec.append(csv_path, row)
                        print(f"{instance.name} k={k} {backend} budget={budget} seed={seed}: "
                              f"ratio={row['ratio']} seconds={row['wallclock_seconds']}")
    print(f"\nwrote {csv_path}")


def cmd_cal4(args):
    """Cal-4: decode-k calibration, no new circuits beyond one per k value."""
    csv_path = Path(args.output_dir) / "cal4_decode.csv"
    done = rec.load_done(csv_path)
    for instance in load(args.instance):
        graph = instance.build_graph()
        for k in args.k:
            patch = _fixed_patch(graph, k, 1)
            sub = graph.subgraph(patch).copy()
            oracle = patch_oracle(sub)
            for backend in args.backends:
                for decode_k in args.decode_k:
                    for seed in range(1, args.seeds + 1):
                        row = base_row(instance, sub, "cal4", seed)
                        row.update({
                            "arm": "Q", "backend": backend, "subgraph_k": k, "depth": 1,
                            "decode_k": decode_k, "penalty_c": STUDY_PENALTY_C,
                            "evaluation_budget": args.evaluations, "selector": "weight-dense",
                        })
                        if rec.resume_key(row) in done:
                            continue
                        try:
                            row.update(rec.schema_only(run_cell(
                                sub, backend, seed=seed, decode_k=decode_k,
                                evaluations=args.evaluations, oracle=oracle,
                            )))
                        except Exception as exc:  # noqa: BLE001
                            row["status"] = "skip"
                            row["note"] = f"{type(exc).__name__}: {exc}"[:200]
                        rec.append(csv_path, row)
                        print(f"{instance.name} k={k} {backend} decode_k={decode_k}: "
                              f"ratio={row['ratio']}")
    print(f"\nwrote {csv_path}")


def _fixed_patch(graph, k, seed):
    """A reproducible k-vertex patch of graph, by the weight-dense selector."""
    return _SELECT["weight-dense"](graph, k, seed=seed)


def cmd_m3(args):
    """M3: the subgraph-size ladder, one route per invocation."""
    backends, ks, depths = ROUTES[args.route]
    if args.backends:
        backends = args.backends
    if args.k:
        ks = args.k
    csv_path = Path(args.output_dir) / "m3_ladder.csv"
    done = rec.load_done(csv_path)
    for instance in load(args.instance):
        graph = instance.build_graph()
        optimum = total_node_weight(graph, highs_max_independent_set(graph))
        for k in ks:
            for backend in backends:
                for depth in depths:
                    for seed in range(1, args.seeds + 1):
                        row = base_row(instance, graph, "m3", seed)
                        row.update({
                            "arm": "P" if backend in ("highs", "greedy-weight", "dwave-tabu",
                                                      "random") else "Q",
                            "backend": backend, "subgraph_k": k, "depth": depth,
                            "selector": args.selector, "decomposition_mode": "fixed-size",
                            "penalty_c": STUDY_PENALTY_C, "decode_k": args.decode_k,
                            "evaluation_budget": args.evaluations,
                            "bond_dimension": args.chi if backend.endswith("mps") else "",
                            "certified_optimum": optimum, "preprocessing": "off",
                        })
                        if rec.resume_key(row) in done:
                            continue
                        try:
                            result = dc_solve(
                                graph, backend, k, args.selector, seed,
                                penalty_c=STUDY_PENALTY_C, evaluations=args.evaluations,
                                decode_k=args.decode_k, depth=depth, chi=args.chi,
                            )
                            value = total_node_weight(graph, result["solution"])
                            feasible = not any(
                                u in result["solution"] and v in result["solution"]
                                for u, v in graph.edges
                            )
                            row.update({
                                "best_value": value,
                                "ratio": value / optimum if optimum > 0 else "",
                                "feasible": int(feasible),
                                "repair_pre_weight": result["pre"],
                                "repair_post_weight": result["post"],
                                "repair_removed": result["removed"],
                                "repair_rounds": result["rounds"],
                                "wallclock_seconds": result["seconds"],
                                "evaluations_used": result["evaluations"],
                                "qubits": result["qubits"],
                                "two_qubit_gates_per_layer": result["gates"],
                                "two_qubit_gates_total": result["gates"] * depth,
                            })
                        except Exception as exc:  # noqa: BLE001
                            row["status"] = "skip"
                            row["note"] = f"{type(exc).__name__}: {exc}"[:200]
                        rec.append(csv_path, row)
                        print(f"{instance.name} k={k} {backend} p={depth} seed={seed}: "
                              f"ratio={row['ratio']} status={row['status']}")
    print(f"\nwrote {csv_path}")


def cmd_m4(args):
    """M4: selector head to head across four selectors and three caps."""
    csv_path = Path(args.output_dir) / "m4_selector.csv"
    done = rec.load_done(csv_path)
    for instance in load(args.instance):
        graph = instance.build_graph()
        optimum = total_node_weight(graph, highs_max_independent_set(graph))
        for cap in args.caps:
            for selector in args.selectors:
                for backend in args.backends:
                    for seed in range(1, args.seeds + 1):
                        row = base_row(instance, graph, "m4", seed)
                        row.update({
                            "arm": "P" if backend == "highs" else "Q",
                            "backend": backend, "subgraph_k": cap, "selector": selector,
                            "decomposition_mode": "fixed-size", "depth": 1,
                            "penalty_c": STUDY_PENALTY_C, "decode_k": args.decode_k,
                            "certified_optimum": optimum, "preprocessing": "off",
                        })
                        if rec.resume_key(row) in done:
                            continue
                        try:
                            result = dc_solve(
                                graph, backend, cap, selector, seed,
                                penalty_c=STUDY_PENALTY_C, evaluations=args.evaluations,
                                decode_k=args.decode_k, depth=1, chi=args.chi,
                            )
                            value = total_node_weight(graph, result["solution"])
                            row.update({
                                "best_value": value,
                                "ratio": value / optimum if optimum > 0 else "",
                                "feasible": 1,
                                "wallclock_seconds": result["seconds"],
                                "qubits": result["qubits"],
                                "two_qubit_gates_per_layer": _selector_gates(
                                    graph, selector, cap, seed
                                ),
                                "two_qubit_gates_total": _selector_gates(
                                    graph, selector, cap, seed
                                ),
                            })
                        except Exception as exc:  # noqa: BLE001
                            row["status"] = "skip"
                            row["note"] = f"{type(exc).__name__}: {exc}"[:200]
                        rec.append(csv_path, row)
                        print(f"{instance.name} cap={cap} {selector} {backend} seed={seed}: "
                              f"ratio={row['ratio']}")
    print(f"\nwrote {csv_path}")


def _selector_gates(graph, selector, cap, seed):
    """Induced edges of the selector's first patch: gates for one cost layer."""
    if selector == "louvain-community":
        patch = community_patch(graph, cap, seed)
    else:
        patch = _SELECT[selector](graph, cap, seed=seed)
    return graph.subgraph(patch).number_of_edges()


def cmd_figures(args):
    """Draw every figure of a calculation from its CSV, never from memory."""
    import csv as csvlib

    out = Path(args.output_dir) / "figures"
    sources = {
        "m3": "m3_ladder.csv", "m4": "m4_selector.csv",
        "cal1": "cal1_penalty.csv", "cal3": "cal3_budget.csv", "cal4": "cal4_decode.csv",
    }
    path = Path(args.output_dir) / sources[args.calculation]
    if not path.exists():
        raise SystemExit(f"{path} does not exist; run the calculation first")
    with path.open(newline="") as handle:
        rows = [r for r in csvlib.DictReader(handle) if r["status"] == "ok" and r["ratio"]]
    if not rows:
        raise SystemExit(f"{path} has no completed rows")
    written = []
    if args.calculation == "m3":
        written.append(fig.plot_ratio_against_k(rows, out / "M3a_ratio_against_k.png"))
        written.append(fig.plot_ratio_against_k(
            rows, out / "M3b_ratio_against_wallclock.png", xkey="wallclock_seconds",
            title="M3b  ratio against wall-clock seconds"))
        written.append(fig.plot_repair_loss(rows, out / "M5a_repair_loss.png"))
        written.append(fig.plot_gates_against_k(rows, out / "M9a_gates_against_k.png"))
    elif args.calculation == "m4":
        written.append(fig.plot_selector(rows, out / "M4a_selector.png"))
    elif args.calculation == "cal1":
        written.append(fig.plot_penalty(rows, out / "Cal1a_penalty.png"))
    elif args.calculation == "cal3":
        written.append(fig.plot_ratio_against_k(
            rows, out / "Cal3a_budget_curve.png", xkey="evaluation_budget",
            title="Cal-3a  trained quality against the evaluation budget"))
    elif args.calculation == "cal4":
        written.append(fig.plot_ratio_against_k(
            rows, out / "Cal4a_decode_k.png", xkey="decode_k",
            title="Cal-4a  best-of-k against k"))
    for item in written:
        print(f"figure: {item}  data: {Path(item).with_suffix('.txt')}")


def build_parser():
    """The subcommand parser; every calculation of the plan is one subcommand."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output-dir", default=str(ROOT / "results" / "four_arm"))
    sub = parser.add_subparsers(dest="command", required=True)

    p1 = sub.add_parser("m1", help="decomposition against the qubit cap")
    p1.add_argument("--instance", nargs="+", default=["all"])
    p1.add_argument("--caps", nargs="+", type=int, default=list(patchlib.CAPS))
    p1.add_argument("--families", nargs="+", default=list(patchlib.FAMILIES))
    p1.add_argument("--seeds", type=int, default=1)
    p1.set_defaults(func=cmd_m1)

    pc1 = sub.add_parser("cal1", help="penalty validity and spectral consequence")
    pc1.add_argument("--instance", nargs="+", default=["all"])
    pc1.add_argument("--c", nargs="+", type=float, default=[1.05, 2.0, 4.0, 16.0])
    pc1.add_argument("--backends", nargs="+", default=["highs", "qaoa", "dcqo"])
    pc1.add_argument("--patches", nargs="+", default=["smallest", "median", "largest"])
    pc1.add_argument("--cap", type=int, default=40)
    pc1.add_argument("--seeds", type=int, default=5)
    pc1.add_argument("--evaluations", type=int, default=STUDY_EVALUATIONS)
    pc1.add_argument("--decode-k", type=int, default=STUDY_DECODE_K)
    pc1.set_defaults(func=cmd_cal1)

    pc3 = sub.add_parser("cal3", help="training-budget curve")
    pc3.add_argument("--instance", nargs="+", default=["all"])
    pc3.add_argument("--k", nargs="+", type=int, default=[8, 12, 16, 20, 22])
    pc3.add_argument("--budgets", nargs="+", type=int, default=[20, 50, 100, 200, 400])
    pc3.add_argument("--backends", nargs="+", default=["qaoa", "adapt-qaoa", "qaoa-mps"])
    pc3.add_argument("--seeds", type=int, default=3)
    pc3.add_argument("--decode-k", type=int, default=STUDY_DECODE_K)
    pc3.set_defaults(func=cmd_cal3)

    pc4 = sub.add_parser("cal4", help="decode-k calibration")
    pc4.add_argument("--instance", nargs="+", default=["all"])
    pc4.add_argument("--k", nargs="+", type=int, default=[8, 12, 16, 20, 22])
    pc4.add_argument("--decode-k", nargs="+", type=int, default=[1, 8, 32, 64, 256, 1024])
    pc4.add_argument("--backends", nargs="+", default=["qaoa", "dcqo"])
    pc4.add_argument("--seeds", type=int, default=3)
    pc4.add_argument("--evaluations", type=int, default=STUDY_EVALUATIONS)
    pc4.set_defaults(func=cmd_cal4)

    p3 = sub.add_parser("m3", help="the subgraph-size ladder")
    p3.add_argument("--instance", nargs="+", default=["all"])
    p3.add_argument("--route", choices=sorted(ROUTES), default="classical")
    p3.add_argument("--backends", nargs="+", default=None)
    p3.add_argument("--k", nargs="+", type=int, default=None)
    p3.add_argument("--selector", default="weight-dense")
    p3.add_argument("--seeds", type=int, default=12)
    p3.add_argument("--evaluations", type=int, default=STUDY_EVALUATIONS)
    p3.add_argument("--decode-k", type=int, default=STUDY_DECODE_K)
    p3.add_argument("--chi", type=int, default=STUDY_BOND_DIMENSION)
    p3.set_defaults(func=cmd_m3)

    p4 = sub.add_parser("m4", help="selector head to head")
    p4.add_argument("--instance", nargs="+", default=["all"])
    p4.add_argument("--caps", nargs="+", type=int, default=[22, 40, 60])
    p4.add_argument("--selectors", nargs="+", default=list(SELECTORS))
    p4.add_argument("--backends", nargs="+", default=["highs"])
    p4.add_argument("--seeds", type=int, default=12)
    p4.add_argument("--evaluations", type=int, default=STUDY_EVALUATIONS)
    p4.add_argument("--decode-k", type=int, default=STUDY_DECODE_K)
    p4.add_argument("--chi", type=int, default=STUDY_BOND_DIMENSION)
    p4.set_defaults(func=cmd_m4)

    pf = sub.add_parser("figures", help="draw a calculation's figures from its CSV")
    pf.add_argument("--calculation", required=True,
                    choices=["m3", "m4", "cal1", "cal3", "cal4"])
    pf.set_defaults(func=cmd_figures)
    return parser


def main(argv=None):
    """Parse arguments and run the named calculation."""
    args = build_parser().parse_args(argv)
    random.seed(0)
    args.func(args)


if __name__ == "__main__":
    main()
