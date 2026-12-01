#!/usr/bin/env python3
"""Named hyperparameter campaigns, each one a parameter this project has
already shown matters, not a parameter chosen for CLI completeness.

Every campaign below traces to a specific control in FAIRNESS.md or a
specific measurement earlier in this project. Run one by name, or all of
them:

    python3 scripts/run_sweep.py --list
    python3 scripts/run_sweep.py --campaign penalty_sensitivity
    python3 scripts/run_sweep.py --campaign ALL

Each campaign writes results/<family>/sweep_<campaign>.csv (resumable:
existing rows are read back and matching cells are skipped, so a
campaign interrupted partway through picks up where it stopped rather
than re-running from row 0).

The six campaigns and where each parameter came from:

penalty_sensitivity
    FAIRNESS.md control 3: "The penalty is a free parameter: every value
    above max_i w_i gives the same optimum and a different Hamiltonian
    ... Control: one multiplicative rule, penalty = c * max_i w_i, with
    c a swept study variable over 1.05, 2.0, 4.0, 16.0." Those four
    values, unchanged, against dcqo and qaoa-warm.

dcqo_schedule_sensitivity
    FAIRNESS.md control 4 ("DCQO does not train ... handing both the
    same unnormalised MWIS Hamiltonian ... hands DCQO a scale-dependent
    [problem]"), and a direct confirmation: the same
    solver, same patch, moved from catastrophic failure through the
    exact certified optimum and back to failure as total_time swept
    2.0 -> 4.0 -> 8.0 -> 16.0 -> 32.0. Those five values, unchanged.

mps_chi_sensitivity
    FAIRNESS.md's simulation-ladder section: "MPS_CHI_MAX is 64 by
    default and is swept, because a fixed chi at 36 vertices on a dense
    conflict patch is an accuracy claim, not a setting." Swept here over
    8, 16, 32, 64, 128 against dcqo (backend="mps"), Aer's own
    matrix_product_state_max_bond_dimension option.

training_budget_sensitivity
    FAIRNESS.md control 5: "qaoa (statevector) 200 [evaluations] ...
    qaoa-mps (TeNPy) 20 ... adapt-qaoa 4 rounds times 60 = 240." Those
    three regimes, plus a lean 20-evaluation cell, against qaoa-warm.

selector_head_to_head
    FAIRNESS.md's "Selector | swept | weight-dense, weight-biased,
    edge-sparse, louvain-community | selection question", and this
    session's own measurement that edge-sparse led on two structurally
    different families (CATS and Mosetti). All 4: weight-dense,
    weight-biased, edge-sparse, and now community (qoregraph.
    preconditioning.subgraphs.divide_by_community), wired for the
    first time; it was recorded as absent here before
    that function existed, not silently dropped.

finite_size_scaling
    The doubling ladder (10, 20, 40, 80,
    160, 320 vertices), backend against instance size at fixed k = 16,
    the literal reading of "finite size scaling comparison of classical
    vs hybrid solver".
"""

from __future__ import annotations

import csv
import pathlib
import sys
import time

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "src"))

import tools.sweep_support as us  # noqa: E402

RESULTS_DIR = _REPO_ROOT / "results"


def _existing_keys(csv_path: pathlib.Path, key_fields: list[str]) -> set[tuple]:
    if not csv_path.exists():
        return set()
    with open(csv_path, newline="") as f:
        return {tuple(row[k] for k in key_fields) for row in csv.DictReader(f)}


def _run_campaign(name: str, family: str, cells: list[dict], out_csv: pathlib.Path):
    extra_fields = sorted({key for cell in cells for key in cell.get("hyperparams", {})})
    key_fields = ["family", "mode", "backend", "k", "seed"] + extra_fields
    done = _existing_keys(out_csv, key_fields)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    exists = out_csv.exists()
    fieldnames = us.RECORD_FIELDS + extra_fields

    with open(out_csv, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()

        for i, cell in enumerate(cells):
            hp = cell.get("hyperparams", {})
            skip_key = tuple(
                str(hp.get(f, cell.get(f, ""))) if f in extra_fields else str(cell.get(f, ""))
                for f in key_fields
            )
            if skip_key in done:
                print(f"[{name} {i + 1}/{len(cells)}] skip (already in {out_csv.name}): {skip_key}")
                continue
            t0 = time.perf_counter()
            solve_cell = {k: v for k, v in cell.items() if k != "hyperparams"}
            row = us.run_one(solve_cell, cell.get("qubit_budget", 16), hp)
            row.update({k: hp.get(k, "") for k in extra_fields})
            print(f"[{name} {i + 1}/{len(cells)}] {row['instance']} mode={row['mode']} "
                  f"backend={row['backend']} k={row['k']}: status={row['status']} ratio={row['ratio']} "
                  f"({time.perf_counter() - t0:.2f}s)")
            writer.writerow(row)
            fh.flush()

    print(f"campaign '{name}': wrote to {out_csv}")


def campaign_penalty_sensitivity():
    cells = []
    for backend in ("dcqo", "qaoa-warm"):
        for c in (1.05, 2.0, 4.0, 16.0):
            for seed in (1, 2, 3):
                cells.append({
                    "family": "mosetti", "instance": "wflo_rect_20_w", "n": None, "density": None,
                    "param_seed": None, "mode": "hybrid", "backend": backend, "preprocessing": "decompose",
                    "k": 12, "seed": seed, "hyperparams": {"penalty_multiplier": c},
                })
    _run_campaign("penalty_sensitivity", "mosetti", cells, RESULTS_DIR / "mosetti" / "sweep_penalty_sensitivity.csv")


def campaign_dcqo_schedule_sensitivity():
    cells = []
    for total_time in (2.0, 4.0, 8.0, 16.0, 32.0):
        for seed in (1, 2, 3):
            cells.append({
                "family": "mosetti", "instance": "wflo_rect_20_w", "n": None, "density": None,
                "param_seed": None, "mode": "hybrid", "backend": "dcqo", "preprocessing": "decompose",
                "k": 12, "seed": seed,
                "hyperparams": {"dcqo_total_time": total_time, "dcqo_time_step": total_time / 10.0,
                                "dcqo_backend": "mps"},
            })
    _run_campaign("dcqo_schedule_sensitivity", "mosetti", cells,
                   RESULTS_DIR / "mosetti" / "sweep_dcqo_schedule_sensitivity.csv")


def campaign_mps_chi_sensitivity():
    cells = []
    for chi in (8, 16, 32, 64, 128):
        for seed in (1, 2, 3):
            cells.append({
                "family": "mosetti", "instance": "wflo_rect_20_w", "n": None, "density": None,
                "param_seed": None, "mode": "hybrid", "backend": "dcqo", "preprocessing": "decompose",
                "k": 12, "seed": seed, "hyperparams": {"mps_chi": chi, "dcqo_backend": "mps"},
            })
    _run_campaign("mps_chi_sensitivity", "mosetti", cells, RESULTS_DIR / "mosetti" / "sweep_mps_chi_sensitivity.csv")


def campaign_training_budget_sensitivity():
    cells = []
    for max_evals in (20, 60, 200, 240):
        for seed in (1, 2, 3):
            cells.append({
                "family": "mosetti", "instance": "wflo_rect_20_w", "n": None, "density": None,
                "param_seed": None, "mode": "hybrid", "backend": "qaoa-warm", "preprocessing": "decompose",
                "k": 12, "seed": seed, "hyperparams": {"max_evaluations": max_evals},
            })
    _run_campaign("training_budget_sensitivity", "mosetti", cells,
                   RESULTS_DIR / "mosetti" / "sweep_training_budget_sensitivity.csv")


def campaign_selector_head_to_head():
    cells = []
    for selector in ("weight-dense", "weight-biased", "edge-sparse", "community"):
        for backend in ("highs", "dcqo"):
            for seed in (1, 2, 3):
                cells.append({
                    "family": "mosetti", "instance": "wflo_rect_80_w", "n": None, "density": None,
                    "param_seed": None, "mode": "hybrid", "backend": backend, "preprocessing": "decompose",
                    "k": 16, "seed": seed, "hyperparams": {"selector": selector},
                })
    _run_campaign("selector_head_to_head", "mosetti", cells,
                   RESULTS_DIR / "mosetti" / "sweep_selector_head_to_head.csv")


def campaign_finite_size_scaling():
    cells = []
    for n in (10, 20, 40, 80, 160, 320):
        for backend in ("highs", "greedy-weight", "dcqo", "qaoa-warm"):
            mode = "classical" if backend in ("highs", "greedy-weight") else "hybrid"
            cells.append({
                "family": "mosetti", "instance": f"wflo_rect_{n}_w", "n": None, "density": None,
                "param_seed": None, "mode": mode, "backend": backend,
                "preprocessing": "decompose" if mode == "hybrid" else None,
                "k": 16 if mode == "hybrid" else None, "seed": 1, "hyperparams": {},
            })
    _run_campaign("finite_size_scaling", "mosetti", cells, RESULTS_DIR / "mosetti" / "sweep_finite_size_scaling.csv")


CAMPAIGNS = {
    "penalty_sensitivity": campaign_penalty_sensitivity,
    "dcqo_schedule_sensitivity": campaign_dcqo_schedule_sensitivity,
    "mps_chi_sensitivity": campaign_mps_chi_sensitivity,
    "training_budget_sensitivity": campaign_training_budget_sensitivity,
    "selector_head_to_head": campaign_selector_head_to_head,
    "finite_size_scaling": campaign_finite_size_scaling,
}


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--campaign", help=f"one of {sorted(CAMPAIGNS)}, or ALL")
    p.add_argument("--list", action="store_true", help="list campaigns and exit")
    args = p.parse_args()

    if args.list or not args.campaign:
        for name, fn in CAMPAIGNS.items():
            doc = (fn.__doc__ or "").strip().split("\n")[0]
            print(f"  {name}")
        return

    names = list(CAMPAIGNS) if args.campaign.upper() == "ALL" else [args.campaign]
    for name in names:
        if name not in CAMPAIGNS:
            raise SystemExit(f"unknown campaign '{name}', see --list")
        CAMPAIGNS[name]()


if __name__ == "__main__":
    main()
