"""One row per cell, one schema, one resumable CSV.

Section 10 of the calculation plan fixes the row. This module is the only
place the column list exists, and check_schema compares it against a record
dictionary in both directions, because a column present in one and absent in
the other drops silently on the next save.

The resume key is the identity block plus the configuration block: a cell is
already done when a row with the same key is in the CSV, and a resumed run
skips it without rebuilding its graph.
"""

import csv
from pathlib import Path

RECORD_COLUMNS = [
    # Identity
    "instance",
    "distribution",
    "vertices",
    "edges",
    "certified_optimum",
    "arm",
    "calculation",
    "seed",
    "helper_commit",
    # Configuration
    "penalty_c",
    "penalty_effective",
    "normalisation_S",
    "schedule_setting",
    "total_time",
    "time_step",
    "evaluation_budget",
    "wallclock_budget",
    "decode_k",
    "bond_dimension",
    "decomposition_mode",
    "selector",
    "preprocessing",
    "subgraph_k",
    "backend",
    "depth",
    # Quality
    "best_value",
    "expectation_value",
    "manifold_probability",
    "manifold_size",
    "ratio",
    "feasible",
    # Repair
    "repair_pre_weight",
    "repair_post_weight",
    "repair_removed",
    "repair_rounds",
    # Cost
    "evaluations_used",
    "wallclock_seconds",
    "qubits",
    "two_qubit_gates_per_layer",
    "two_qubit_gates_total",
    "circuit_depth",
    "evolution_time",
    # Emulation
    "schmidt_rank",
    "truncation_weight",
    "second_run_energy",
    "second_run_difference",
    # Status
    "status",
    "note",
]

RESUME_KEY = (
    "instance",
    "calculation",
    "arm",
    "backend",
    "subgraph_k",
    "selector",
    "decomposition_mode",
    "penalty_c",
    "bond_dimension",
    "depth",
    "schedule_setting",
    "preprocessing",
    "seed",
)


def blank_record():
    """A record with every column present and empty, so no column can go missing."""
    return {column: "" for column in RECORD_COLUMNS}


def check_schema(record):
    """Compare a record against RECORD_COLUMNS in both directions.

    Args:
        record: The record dictionary to check.

    Raises:
        ValueError: If a column is missing from the record or absent from the schema.
    """
    missing = [c for c in RECORD_COLUMNS if c not in record]
    extra = [c for c in record if c not in RECORD_COLUMNS]
    if missing or extra:
        msg = f"record schema drift: missing={missing} extra={extra}"
        raise ValueError(msg)


def schema_only(result):
    """The subset of a harness result that belongs in a row.

    ``harness.run_cell`` also returns the repaired vertex set, which the outer
    loop needs and the record has no column for. Filtering here rather than at
    each call site keeps the schema check as the single gate it is meant to be.
    """
    return {key: value for key, value in result.items() if key in RECORD_COLUMNS}


def resume_key(record):
    """The tuple that identifies a cell for resume purposes."""
    return tuple(str(record.get(column, "")) for column in RESUME_KEY)


def load_done(csv_path):
    """Return the set of resume keys already present in csv_path."""
    path = Path(csv_path)
    if not path.exists():
        return set()
    done = set()
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            done.add(tuple(str(row.get(column, "")) for column in RESUME_KEY))
    return done


def append(csv_path, record):
    """Append one checked record, writing the header on first use.

    Args:
        csv_path: Destination CSV.
        record: The record dictionary, checked against RECORD_COLUMNS.
    """
    check_schema(record)
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RECORD_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(record)
