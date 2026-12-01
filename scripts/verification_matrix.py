"""Every solving path of the package, run and checked here, with the
results written to a log.

Calls tools.sweep_support.run_one directly (in-process), not a
subprocess against a CLI: unified_solve.py, the script this file used
to subprocess against, is retired (run.py is the 1 CLI this project
has now), and run_one is the library function that survived the
retirement, imported the same way scripts/run_sweep.py imports it.
"dcqo-mps" is gone as a backend name throughout, replaced by
backend="dcqo" with hyperparams={"dcqo_backend": "mps"}, matching
solvers/dcqo_solver.py's own single-backend, parameter-selected shape.
"""

import pathlib
import sys

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "src"))

from tools.sweep_support import run_one

RUNS = [
    ("classical, full graph, greedy-weight",
     {"family": "mosetti", "instance": "wflo_rect_80_w", "n": None, "density": None, "param_seed": None,
      "mode": "classical", "backend": "greedy-weight", "preprocessing": None, "k": None, "seed": 1}, {}),
    ("quantum, direct, dcqo (statevector)",
     {"family": "erdos-renyi", "instance": None, "n": 12, "density": 0.3, "param_seed": 1,
      "mode": "quantum", "backend": "dcqo", "preprocessing": None, "k": None, "seed": 1}, {}),
    ("quantum, direct, dcqo (mps)",
     {"family": "erdos-renyi", "instance": None, "n": 10, "density": 0.3, "param_seed": 1,
      "mode": "quantum", "backend": "dcqo", "preprocessing": None, "k": None, "seed": 1},
     {"dcqo_backend": "mps"}),
    ("quantum, direct, refused (n > budget)",
     {"family": "mosetti", "instance": "wflo_rect_80_w", "n": None, "density": None, "param_seed": None,
      "mode": "quantum", "backend": "dcqo", "preprocessing": None, "k": None, "seed": 1}, {}),
    ("hybrid, decompose, dcqo",
     {"family": "mosetti", "instance": "wflo_rect_80_w", "n": None, "density": None, "param_seed": None,
      "mode": "hybrid", "backend": "dcqo", "preprocessing": "decompose", "k": 16, "seed": 1}, {}),
    ("hybrid, decompose, qaoa-warm",
     {"family": "mosetti", "instance": "wflo_rect_20_w", "n": None, "density": None, "param_seed": None,
      "mode": "hybrid", "backend": "qaoa-warm", "preprocessing": "decompose", "k": 12, "seed": 1}, {}),
    ("hybrid, decompose, dcqo (mps)",
     {"family": "mosetti", "instance": "wflo_rect_20_w", "n": None, "density": None, "param_seed": None,
      "mode": "hybrid", "backend": "dcqo", "preprocessing": "decompose", "k": 12, "seed": 1},
     {"dcqo_backend": "mps"}),
    ("hybrid, decompose, community selector, highs",
     {"family": "mosetti", "instance": "wflo_rect_80_w", "n": None, "density": None, "param_seed": None,
      "mode": "hybrid", "backend": "highs", "preprocessing": "decompose", "k": 16, "seed": 1},
     {"selector": "community"}),
    ("hybrid, reduce (Angara et al.), dcqo",
     {"family": "erdos-renyi", "instance": None, "n": 60, "density": 0.045, "param_seed": 2,
      "mode": "hybrid", "backend": "dcqo", "preprocessing": "reduce", "k": None, "seed": 2}, {}),
]

LOG_PATH = _REPO_ROOT / "verification_log.txt"

results = []
for label, cell, hyperparams in RUNS:
    row = run_one(cell, qubit_budget=16, hyperparams=hyperparams)
    results.append((label, cell, hyperparams, row))
    print(f"[{label}]")
    for key in ("status", "raw_feasible", "value", "certified_optimum", "ratio", "wallclock_s"):
        print(f"  {key}={row.get(key)}")
    print()

with open(LOG_PATH, "w") as f:
    for label, cell, hyperparams, row in results:
        f.write(f"=== {label} ===\n")
        f.write(f"cell={cell} hyperparams={hyperparams}\n")
        for key in ("status", "raw_feasible", "value", "certified_optimum", "ratio", "wallclock_s"):
            f.write(f"{key}={row.get(key)}\n")
        f.write("\n")
print(f"wrote {LOG_PATH}")
