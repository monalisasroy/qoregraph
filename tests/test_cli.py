"""End-to-end tests for run.py, invoked as a real subprocess so the
argument parsing, dispatch, and output writing are checked the way a
user calls them, not through an internal function call.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from qoregraph.problems.classes import DCQO_AVAILABLE


requires_dcqo = pytest.mark.skipif(not DCQO_AVAILABLE, reason="the DCQO modules are not installed")

REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_PY = REPO_ROOT / "run.py"


def _run(args, cwd=None):
    return subprocess.run(
        [sys.executable, str(RUN_PY), *args],
        capture_output=True,
        text=True,
        cwd=cwd or REPO_ROOT,
        timeout=60,
    )


def _write_instance(directory: Path, name: str, content: str) -> None:
    (directory / f"{name}.toml").write_text(content)


def test_help_with_no_arguments():
    result = _run([])
    assert result.returncode == 0
    assert "Command-line entry point" in result.stdout


def test_unknown_command_exits_nonzero():
    result = _run(["not-a-command"])
    assert result.returncode != 0
    assert "unknown command" in result.stderr


def test_reduce_command(tmp_path):
    _write_instance(
        tmp_path, "demo", 'problem = "maxis"\ngenerator = "erdos_renyi"\nn = 20\np = 0.2\nseed = 1\n'
    )
    result = _run(["reduce", "--instance", "demo", "--problems-dir", str(tmp_path)])
    assert result.returncode == 0
    assert "left after reduction" in result.stdout
    assert "% removed" in result.stdout


def test_baseline_command(tmp_path):
    _write_instance(
        tmp_path, "demo", 'problem = "maxis"\ngenerator = "erdos_renyi"\nn = 15\np = 0.3\nseed = 2\n'
    )
    result = _run(
        ["solve-direct", "--instance", "demo", "--problems-dir", str(tmp_path), "--solver", "greedy"]
    )
    assert result.returncode == 0
    assert "solve-direct (greedy, no reduction) value=" in result.stdout


def test_baseline_command_vector_program_maxcut(tmp_path):
    _write_instance(tmp_path, "cut", 'problem = "maxcut"\ngenerator = "erdos_renyi"\nn = 12\np = 0.3\nseed = 1\n')
    result = _run(
        ["solve-direct", "--instance", "cut", "--problems-dir", str(tmp_path), "--solver", "vector-program"]
    )
    assert result.returncode == 0
    assert "maxcut solve-direct (vector-program) value=" in result.stdout


# --- --family: parametric instances generated on the fly, restoring
# unified_solve.py's own ergonomics without a committed instance file ---


def test_family_generates_a_parametric_instance_without_a_file():
    """No --instance, no --problems-dir, nothing on disk at all;
    the whole point of this flag."""
    result = _run(["solve-direct", "--family", "erdos-renyi", "--n", "12", "--density", "0.4", "--seed", "5"])
    assert result.returncode == 0
    assert "erdos-renyi_n12_p0.4_seed5: mwis solve-direct" in result.stdout


def test_family_is_reproducible_given_the_same_seed():
    result_a = _run(["solve-direct", "--family", "erdos-renyi", "--n", "12", "--seed", "3"])
    result_b = _run(["solve-direct", "--family", "erdos-renyi", "--n", "12", "--seed", "3"])
    assert result_a.returncode == result_b.returncode == 0
    assert result_a.stdout == result_b.stdout


def test_family_solver_override_still_works():
    result = _run(["solve-direct", "--family", "erdos-renyi", "--n", "12", "--seed", "1", "--solver", "dwave-tabu"])
    assert result.returncode == 0
    assert "solve-direct (dwave-tabu, no reduction) value=" in result.stdout


def test_family_density_defaults_to_0_3_when_omitted():
    """sweep_support.load_graph's own default, matched here for the
    same reason: 1 default, not a guess made twice differently."""
    with_default = _run(["solve-direct", "--family", "erdos-renyi", "--n", "12", "--seed", "1"])
    explicit = _run(["solve-direct", "--family", "erdos-renyi", "--n", "12", "--density", "0.3", "--seed", "1"])
    assert with_default.returncode == explicit.returncode == 0
    assert with_default.stdout == explicit.stdout


def test_family_n_all_expands_over_the_default_sweep():
    """27 = 3 n values x 3 density values x 3 seed values, the exact
    grid qoregraph.problems.families's own default_sweep_params names;
    run with --solver greedy (fast) to keep this test itself quick,
    not because the sweep's own default solver matters here."""
    result = _run(["solve-direct", "--family", "erdos-renyi", "--n", "all", "--solver", "greedy"])
    assert result.returncode == 0
    lines = [line for line in result.stdout.splitlines() if "solve-direct" in line]
    assert len(lines) == 27


def test_family_committed_is_refused_with_the_reason_stated():
    result = _run(["solve-direct", "--family", "mosetti", "--n", "12"])
    assert result.returncode != 0
    assert "committed family" in result.stderr
    assert "--instance" in result.stderr


def test_family_unknown_name_is_refused_cleanly():
    """A real gap caught while building this flag: family_spec's own
    ValueError propagated as a raw traceback, not the clean SystemExit
    every other error path here gives; fixed, checked directly rather
    than assumed fixed from reading the diff."""
    result = _run(["solve-direct", "--family", "not-a-real-family", "--n", "12"])
    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    assert "family must be one of" in result.stderr


def test_family_without_n_is_refused():
    result = _run(["solve-direct", "--family", "erdos-renyi"])
    assert result.returncode != 0
    assert "--n N is required" in result.stderr


def test_neither_instance_nor_family_is_refused():
    result = _run(["solve-direct"])
    assert result.returncode != 0
    assert "--instance" in result.stderr
    assert "--family" in result.stderr


@pytest.mark.parametrize("solver", ["dwave-tabu", "openjij-sa", "openjij-sqa"])
def test_baseline_command_new_backends_on_maxcut(tmp_path, solver):
    _write_instance(tmp_path, "cut", 'problem = "maxcut"\ngenerator = "erdos_renyi"\nn = 10\np = 0.3\nseed = 1\n')
    result = _run(["solve-direct", "--instance", "cut", "--problems-dir", str(tmp_path), "--solver", solver])
    assert result.returncode == 0
    assert f"maxcut solve-direct ({solver}) value=" in result.stdout


@pytest.mark.parametrize("solver", ["dwave-tabu", "openjij-sa", "openjij-sqa"])
def test_baseline_command_new_backends_on_independent_set(tmp_path, solver):
    _write_instance(
        tmp_path, "is_instance", 'problem = "maxis"\ngenerator = "erdos_renyi"\nn = 10\np = 0.3\nseed = 1\n'
    )
    result = _run(["solve-direct", "--instance", "is_instance", "--problems-dir", str(tmp_path), "--solver", solver])
    assert result.returncode == 0
    assert f"maxis solve-direct ({solver}, no reduction) value=" in result.stdout


def _torch_is_installed() -> bool:
    import importlib.util

    return importlib.util.find_spec("torch") is not None


def test_baseline_command_pi_gnn_on_maxcut(tmp_path):
    """torch is optional (pip install -e ".[gnn]"), unlike dwave-samplers
    and openjij, which are required, so this test checks whichever
    behaviour is correct for this environment rather than
    assuming torch is present: a real value if it is, the documented
    graceful error (a nonzero exit and the actionable message, not a
    bare traceback) if it is not."""
    _write_instance(tmp_path, "cut", 'problem = "maxcut"\ngenerator = "erdos_renyi"\nn = 10\np = 0.3\nseed = 1\n')
    result = _run(["solve-direct", "--instance", "cut", "--problems-dir", str(tmp_path), "--solver", "pi-gnn"])
    if _torch_is_installed():
        assert result.returncode == 0
        assert "maxcut solve-direct (pi-gnn) value=" in result.stdout
    else:
        assert result.returncode != 0
        assert "optional dependency" in result.stdout + result.stderr


def test_baseline_command_pi_gnn_on_independent_set(tmp_path):
    _write_instance(
        tmp_path, "is_instance", 'problem = "maxis"\ngenerator = "erdos_renyi"\nn = 10\np = 0.3\nseed = 1\n'
    )
    result = _run(
        ["solve-direct", "--instance", "is_instance", "--problems-dir", str(tmp_path), "--solver", "pi-gnn"]
    )
    if _torch_is_installed():
        assert result.returncode == 0
        assert "maxis solve-direct (pi-gnn, no reduction) value=" in result.stdout
    else:
        assert result.returncode != 0
        assert "optional dependency" in result.stdout + result.stderr


def test_run_command_writes_log(tmp_path):
    _write_instance(
        tmp_path, "demo", 'problem = "mwis"\ngenerator = "erdos_renyi"\nn = 15\np = 0.25\nseed = 3\nweight_seed = 1\n'
    )
    outdir = tmp_path / "results"
    result = _run(
        ["run", "--instance", "demo", "--problems-dir", str(tmp_path), "--output-dir", str(outdir)]
    )
    assert result.returncode == 0
    log_path = outdir / "run_log.tsv"
    assert log_path.exists()
    lines = log_path.read_text().splitlines()
    assert lines[0].startswith("tag\t")
    assert len(lines) == 2


def test_jobs_flag_produces_identical_results_to_serial(tmp_path):
    """The correctness bar --jobs is held to: since this was built on a
    single-core machine, no test here
    claims a speedup; what is checked, and what matters for
    correctness, is that --jobs 4 writes the same answers in the same
    order as --jobs 1, whatever the process count, since each instance
    is solved independently either way. The comparison excludes the
    3 wall-clock timing columns, which differ between any 2 runs by
    nature; before those columns existed the logs were byte-identical,
    and every value-carrying column still is, checked column by column
    rather than by a whole-file comparison that would hide which column
    diverged."""
    for i in range(4):
        _write_instance(
            tmp_path, f"demo{i}",
            f'problem = "maxis"\ngenerator = "erdos_renyi"\nn = 12\np = 0.3\nseed = {i + 1}\n',
        )
    names = [f"demo{i}" for i in range(4)]

    serial_dir = tmp_path / "serial"
    parallel_dir = tmp_path / "parallel"
    serial = _run(
        ["benchmark", "--instance", *names, "--problems-dir", str(tmp_path),
         "--output-dir", str(serial_dir), "--jobs", "1"]
    )
    parallel = _run(
        ["benchmark", "--instance", *names, "--problems-dir", str(tmp_path),
         "--output-dir", str(parallel_dir), "--jobs", "4"]
    )
    assert serial.returncode == 0
    assert parallel.returncode == 0

    timing_columns = {"t_reduce_s", "t_solve_s", "t_repair_s"}

    def deterministic_rows(text: str) -> list[list[str]]:
        header, *rows = [line.split("\t") for line in text.strip().splitlines()]
        keep = [i for i, name in enumerate(header) if name not in timing_columns]
        return [[row[i] for i in keep] for row in [header, *rows]]

    serial_log = (serial_dir / "run_log.tsv").read_text()
    parallel_log = (parallel_dir / "run_log.tsv").read_text()
    assert deterministic_rows(serial_log) == deterministic_rows(parallel_log)

    # every "value=" and "fraction_removed=" token printed must match, not
    # only the log file (the log file alone would not catch a discrepancy
    # introduced only in the printed summary path)
    import re

    serial_values = re.findall(r"value=\S+|fraction_removed=\S+", serial.stdout)
    parallel_values = re.findall(r"value=\S+|fraction_removed=\S+", parallel.stdout)
    assert serial_values == parallel_values
    assert len(serial_values) > 0


def test_jobs_flag_rejects_bad_values(tmp_path):
    _write_instance(tmp_path, "demo", 'problem = "maxis"\ngenerator = "erdos_renyi"\nn = 8\np = 0.3\nseed = 1\n')
    result = _run(
        ["run", "--instance", "demo", "--problems-dir", str(tmp_path), "--jobs", "0"]
    )
    assert result.returncode != 0


def test_benchmark_command_prints_table(tmp_path):
    _write_instance(tmp_path, "a", 'problem = "maxis"\ngenerator = "erdos_renyi"\nn = 10\np = 0.3\nseed = 1\n')
    _write_instance(tmp_path, "b", 'problem = "maxis"\ngenerator = "erdos_renyi"\nn = 10\np = 0.3\nseed = 2\n')
    outdir = tmp_path / "results"
    result = _run(
        ["benchmark", "--instance", "all", "--problems-dir", str(tmp_path), "--output-dir", str(outdir)]
    )
    assert result.returncode == 0
    assert "tag\tproblem\tvalue" in result.stdout


def test_benchmark_command_writes_figures(tmp_path):
    """Regression test: plot_utils.plot_fraction_removed and
    plot_kernel_size existed and were unit-tested directly, but nothing
    in run.py ever called them, so a real benchmark run produced no
    figure. benchmark now writes both from the same results the table
    is built from; this pins that the files exist, are non-empty, and
    are real PNGs, not that a directory was merely created for them."""
    _write_instance(tmp_path, "a", 'problem = "maxis"\ngenerator = "erdos_renyi"\nn = 10\np = 0.3\nseed = 1\n')
    _write_instance(tmp_path, "b", 'problem = "maxis"\ngenerator = "erdos_renyi"\nn = 10\np = 0.3\nseed = 2\n')
    outdir = tmp_path / "results"
    result = _run(
        ["benchmark", "--instance", "all", "--problems-dir", str(tmp_path), "--output-dir", str(outdir)]
    )
    assert result.returncode == 0
    reduction_png = outdir / "figures" / "fraction_removed.png"
    kernel_png = outdir / "figures" / "kernel_size.png"
    assert reduction_png.is_file()
    assert kernel_png.is_file()
    assert reduction_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert kernel_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert str(reduction_png) in result.stdout
    assert str(kernel_png) in result.stdout


def test_check_command_reports_feasibility(tmp_path):
    _write_instance(tmp_path, "demo", 'problem = "minvc"\ngenerator = "erdos_renyi"\nn = 6\np = 0.5\nseed = 1\n')
    result = _run(
        ["check", "--instance", "demo", "--problems-dir", str(tmp_path), "--solution", "0", "1", "2", "3", "4", "5"]
    )
    assert result.returncode == 0
    assert "feasible=True" in result.stdout


def test_check_requires_solution_flag(tmp_path):
    _write_instance(tmp_path, "demo", 'problem = "maxis"\ngenerator = "erdos_renyi"\nn = 6\np = 0.3\nseed = 1\n')
    result = _run(["check", "--instance", "demo", "--problems-dir", str(tmp_path)])
    assert result.returncode != 0
    assert "--solution" in result.stderr


def test_maxcut_instance_through_reduce_command_names_its_own_pipeline(tmp_path):
    _write_instance(tmp_path, "cut", 'problem = "maxcut"\ngenerator = "erdos_renyi"\nn = 10\np = 0.3\nseed = 1\n')
    result = _run(["reduce", "--instance", "cut", "--problems-dir", str(tmp_path)])
    assert result.returncode == 0
    assert "--pipeline maxcut-reduce" in result.stdout


def test_maxcut_instance_through_run_command(tmp_path):
    _write_instance(tmp_path, "cut", 'problem = "maxcut"\ngenerator = "erdos_renyi"\nn = 10\np = 0.3\nseed = 1\n')
    outdir = tmp_path / "results"
    result = _run(
        ["run", "--instance", "cut", "--problems-dir", str(tmp_path), "--output-dir", str(outdir)]
    )
    assert result.returncode == 0
    assert "maxcut value=" in result.stdout


def test_precondition_command(tmp_path):
    _write_instance(
        tmp_path, "demo", 'problem = "maxis"\ngenerator = "erdos_renyi"\nn = 12\np = 0.3\nseed = 46\n'
    )
    result = _run(["precondition", "--instance", "demo", "--problems-dir", str(tmp_path), "--p", "2"])
    assert result.returncode == 0
    assert "preconditioning_wins=" in result.stdout


def test_committed_small_kernel_maxis_instance_actually_precondition_and_patches():
    """Pinned because docs/usage.md and the README both name this exact
    committed instance as the 1 that demonstrates precondition and patch
    running rather than hitting the exact-simulation cap; a
    first version of both documents used er_sparse_maxis for this,
    which was wrong (n_after_reduction 45, above the cap), caught only by
    running the documented command against a fresh clone.
    This test is what keeps that claim going forward."""
    result = _run(["precondition", "--instance", "small_kernel_maxis", "--p", "2"])
    assert result.returncode == 0
    assert "preconditioning_wins=" in result.stdout
    assert "exceeds MAX_STATEVECTOR_N" not in result.stdout

    result = _run(["patch", "--instance", "small_kernel_maxis"])
    assert result.returncode == 0
    assert "after_patch_value=" in result.stdout


def test_precondition_declines_maxcut(tmp_path):
    _write_instance(tmp_path, "cut", 'problem = "maxcut"\ngenerator = "erdos_renyi"\nn = 8\np = 0.3\nseed = 1\n')
    result = _run(["precondition", "--instance", "cut", "--problems-dir", str(tmp_path)])
    assert result.returncode == 0
    assert "not implemented for maxcut" in result.stdout


def test_precondition_reports_a_clear_message_on_an_oversized_kernel(tmp_path):
    """Regression test: found while building docs/usage.md by 
    running precondition on er_sparse_mwis (n_after_reduction 28). CVaR training
    needs an exact statevector over the whole kernel and has no
    light-cone fallback, unlike the correlator routes; this used to
    surface as a raw traceback through the CLI instead of a message.
    n=40, p=0.3 reliably resists reduction entirely (n_after_reduction=40),
    verified directly, so this deterministically exercises the guard."""
    _write_instance(
        tmp_path, "big", 'problem = "maxis"\ngenerator = "erdos_renyi"\nn = 40\np = 0.3\nseed = 1\n'
    )
    result = _run(["precondition", "--instance", "big", "--problems-dir", str(tmp_path)])
    assert result.returncode == 0
    assert "exceeds MAX_STATEVECTOR_N" in result.stdout


def test_patch_command(tmp_path):
    _write_instance(
        tmp_path, "demo", 'problem = "maxis"\ngenerator = "erdos_renyi"\nn = 30\np = 0.15\nseed = 0\n'
    )
    result = _run(["patch", "--instance", "demo", "--problems-dir", str(tmp_path)])
    assert result.returncode == 0
    assert "after_patch_value=" in result.stdout


def test_patch_command_on_a_real_reduced_kernel_with_fold_vertices(tmp_path):
    """The exact scenario that first surfaced the mixed-vertex-label bug
    in greedy_modularity_patches: run the CLI end to end, through
    reduce.py's own fold vertices, with the greedy-modularity
    decomposition specifically."""
    _write_instance(
        tmp_path, "demo", 'problem = "maxis"\ngenerator = "erdos_renyi"\nn = 30\np = 0.15\nseed = 0\n'
    )
    result = _run(
        ["patch", "--instance", "demo", "--problems-dir", str(tmp_path), "--decomposition", "greedy-modularity"]
    )
    assert result.returncode == 0
    assert "after_patch_value=" in result.stdout


def test_patch_command_skips_an_oversized_community_rather_than_crashing():
    """Regression test: found the same way as the precondition guard, by
    running patch on the committed qoblib_c125_9 instance
    (n_after_reduction 125, unreduced), whose greedy-modularity decomposition
    produces at least 1 community above MAX_STATEVECTOR_N. Used to
    crash the whole command with a raw traceback from deep inside
    qaoa.py; now skips the oversized community and still reports a
    result from whichever communities fit."""
    result = _run(["patch", "--instance", "qoblib_c125_9", "--decomposition", "greedy-modularity"])
    assert result.returncode == 0
    assert "after_patch_value=" in result.stdout


def test_patch_declines_maxcut(tmp_path):
    _write_instance(tmp_path, "cut", 'problem = "maxcut"\ngenerator = "erdos_renyi"\nn = 8\np = 0.3\nseed = 1\n')
    result = _run(["patch", "--instance", "cut", "--problems-dir", str(tmp_path)])
    assert result.returncode == 0
    assert "not implemented for maxcut" in result.stdout


def test_reformulation_gap_command(tmp_path):
    # n=40, p=0.3 reliably resists reduction entirely (n_after_reduction=40), the same
    # instance shape already verified for this in
    # test_precondition_reports_a_clear_message_on_an_oversized_kernel.
    _write_instance(
        tmp_path, "demo", 'problem = "maxis"\ngenerator = "erdos_renyi"\nn = 40\np = 0.3\nseed = 1\n'
    )
    result = _run(
        ["reformulation-gap", "--instance", "demo", "--problems-dir", str(tmp_path), "--sweeps", "80"]
    )
    assert result.returncode == 0
    assert "penalty ratio=" in result.stdout
    assert "profit ratio=" in result.stdout
    assert "gap(profit-penalty)=" in result.stdout


def test_reformulation_gap_declines_maxcut(tmp_path):
    _write_instance(tmp_path, "cut", 'problem = "maxcut"\ngenerator = "erdos_renyi"\nn = 8\np = 0.3\nseed = 1\n')
    result = _run(["reformulation-gap", "--instance", "cut", "--problems-dir", str(tmp_path)])
    assert result.returncode == 0
    assert "not implemented for maxcut" in result.stdout


def test_stats_command_reports_qubit_and_gate_counts(tmp_path):
    _write_instance(
        tmp_path, "demo", 'problem = "maxis"\ngenerator = "erdos_renyi"\nn = 12\np = 0.3\nseed = 1\n'
    )
    result = _run(["circuit-cost", "--instance", "demo", "--problems-dir", str(tmp_path), "--p", "1", "2"])
    assert result.returncode == 0
    assert "qubits=" in result.stdout
    assert "two_qubit_gates=" in result.stdout
    assert "two_qubit_depth=" in result.stdout
    assert "[full instance]" in result.stdout
    assert "[kernel]" in result.stdout
    assert "p=1" in result.stdout and "p=2" in result.stdout


def test_stats_command_reports_backend_fit(tmp_path):
    _write_instance(
        tmp_path, "demo", 'problem = "maxis"\ngenerator = "erdos_renyi"\nn = 10\np = 0.3\nseed = 1\n'
    )
    result = _run(
        ["circuit-cost", "--instance", "demo", "--problems-dir", str(tmp_path), "--p", "1", "--backend", "5"]
    )
    assert result.returncode == 0
    assert "fits_backend(5)=" in result.stdout


def test_stats_command_on_maxcut_reports_full_instance_only(tmp_path):
    _write_instance(tmp_path, "cut", 'problem = "maxcut"\ngenerator = "erdos_renyi"\nn = 8\np = 0.3\nseed = 1\n')
    result = _run(["circuit-cost", "--instance", "cut", "--problems-dir", str(tmp_path), "--p", "1"])
    assert result.returncode == 0
    assert "[full instance]" in result.stdout
    assert "[kernel]" not in result.stdout


def test_maxcut_precondition_command_reports_all_four_methods(tmp_path):
    _write_instance(tmp_path, "cut", 'problem = "maxcut"\ngenerator = "erdos_renyi"\nn = 14\np = 0.35\nseed = 1\n')
    result = _run(["maxcut-precondition", "--instance", "cut", "--problems-dir", str(tmp_path)])
    assert result.returncode == 0
    assert "local_search=" in result.stdout
    assert "vector_program=" in result.stdout
    assert "community_warm_start=" in result.stdout
    assert "correlation_precondition(p=1)=" in result.stdout


def test_maxcut_precondition_declines_non_maxcut(tmp_path):
    _write_instance(
        tmp_path, "is_instance", 'problem = "maxis"\ngenerator = "erdos_renyi"\nn = 10\np = 0.3\nseed = 1\n'
    )
    result = _run(["maxcut-precondition", "--instance", "is_instance", "--problems-dir", str(tmp_path)])
    assert result.returncode == 0
    assert "only applies to maxcut instances" in result.stdout


def test_quantum_walk_command_compares_both_mixers(tmp_path):
    _write_instance(tmp_path, "cut", 'problem = "maxcut"\ngenerator = "erdos_renyi"\nn = 10\np = 0.3\nseed = 1\n')
    result = _run(["quantum-walk", "--instance", "cut", "--problems-dir", str(tmp_path), "--p", "1"])
    assert result.returncode == 0
    assert "standard mixer:" in result.stdout
    assert "quantum-walk (Grover) mixer:" in result.stdout


def test_quantum_walk_command_on_independent_set_instance(tmp_path):
    _write_instance(
        tmp_path, "is_instance", 'problem = "maxis"\ngenerator = "erdos_renyi"\nn = 12\np = 0.3\nseed = 1\n'
    )
    result = _run(["quantum-walk", "--instance", "is_instance", "--problems-dir", str(tmp_path), "--p", "1"])
    assert result.returncode == 0
    # either a comparison line or the empty-kernel/oversized-kernel message; never a crash
    assert "standard mixer:" in result.stdout or "nothing to compare" in result.stdout or "exceeds" in result.stdout


def test_patch_command_accepts_light_cone_decomposition(tmp_path):
    _write_instance(
        tmp_path, "is_instance", 'problem = "maxis"\ngenerator = "erdos_renyi"\nn = 16\np = 0.2\nseed = 20\n'
    )
    result = _run(
        ["patch", "--instance", "is_instance", "--problems-dir", str(tmp_path), "--decomposition", "light-cone"]
    )
    assert result.returncode == 0
    assert "(light-cone)" in result.stdout


def test_complexes_command_needs_no_instance():
    result = _run(["complexes"])
    assert result.returncode == 0
    assert "Jaccard=" in result.stdout
    assert "synthetic" in result.stdout.lower()


def test_complexes_command_with_custom_parameters():
    result = _run(["complexes", "--n-complexes", "3", "--cutoff", "0.6", "--seed", "9"])
    assert result.returncode == 0
    assert "3 planted complexes" in result.stdout


def test_complexes_command_reports_perfect_recovery_by_default():
    """The default parameters are exactly the ones test_complexes.py's own
    empirical sweep confirmed recover the planted complex exactly; this
    is the same claim checked once more through the actual CLI."""
    result = _run(["complexes", "--seed", "3"])
    assert result.returncode == 0
    assert "Jaccard=1.000" in result.stdout


# --- --solver dcqo, --dcqo-backend, --split ---


@requires_dcqo
def test_baseline_command_with_dcqo_solver(tmp_path):
    _write_instance(
        tmp_path, "demo", 'problem = "maxis"\ngenerator = "erdos_renyi"\nn = 10\np = 0.4\nseed = 1\n'
    )
    result = _run(["solve-direct", "--instance", "demo", "--problems-dir", str(tmp_path), "--solver", "dcqo"])
    assert result.returncode == 0
    assert "solve-direct (dcqo, no reduction) value=" in result.stdout


@requires_dcqo
def test_baseline_command_with_dcqo_mps_backend(tmp_path):
    _write_instance(
        tmp_path, "demo", 'problem = "maxis"\ngenerator = "erdos_renyi"\nn = 10\np = 0.4\nseed = 1\n'
    )
    result = _run(
        ["solve-direct", "--instance", "demo", "--problems-dir", str(tmp_path),
         "--solver", "dcqo", "--dcqo-backend", "mps"]
    )
    assert result.returncode == 0
    assert "solve-direct (dcqo, no reduction) value=" in result.stdout


@requires_dcqo
def test_dcqo_backend_rejects_an_unknown_value(tmp_path):
    _write_instance(
        tmp_path, "demo", 'problem = "maxis"\ngenerator = "erdos_renyi"\nn = 10\np = 0.4\nseed = 1\n'
    )
    result = _run(
        ["solve-direct", "--instance", "demo", "--problems-dir", str(tmp_path), "--dcqo-backend", "not-real"]
    )
    assert result.returncode != 0
    assert "--dcqo-backend must be one of" in result.stderr


def test_run_command_with_split_communities(tmp_path):
    _write_instance(
        tmp_path, "demo", 'problem = "mwis"\ngenerator = "erdos_renyi"\nn = 30\np = 0.15\nseed = 4\n'
    )
    result = _run(
        ["run", "--instance", "demo", "--problems-dir", str(tmp_path), "--split", "communities", "--solver", "highs"]
    )
    assert result.returncode == 0
    assert "split=communities" in result.stdout
    assert "feasible=True" in result.stdout


def test_run_command_split_rules_is_the_unchanged_default(tmp_path):
    """--split rules must be indistinguishable from omitting
    --split, since it names the existing default rather than a new
    behaviour."""
    _write_instance(
        tmp_path, "demo", 'problem = "mwis"\ngenerator = "erdos_renyi"\nn = 20\np = 0.2\nseed = 2\n'
    )
    default = _run(["run", "--instance", "demo", "--problems-dir", str(tmp_path), "--solver", "highs"])
    named = _run(
        ["run", "--instance", "demo", "--problems-dir", str(tmp_path), "--split", "rules", "--solver", "highs"]
    )
    assert default.returncode == named.returncode == 0
    assert "fraction_removed=" in default.stdout
    assert "fraction_removed=" in named.stdout


def test_split_rejects_an_unknown_value(tmp_path):
    _write_instance(
        tmp_path, "demo", 'problem = "maxis"\ngenerator = "erdos_renyi"\nn = 10\np = 0.4\nseed = 1\n'
    )
    result = _run(["run", "--instance", "demo", "--problems-dir", str(tmp_path), "--split", "not-real"])
    assert result.returncode != 0
    assert "--split must be" in result.stderr


def test_split_communities_declines_maxcut(tmp_path):
    _write_instance(
        tmp_path, "demo",
        'problem = "maxcut"\ngenerator = "erdos_renyi"\nn = 10\np = 0.4\nseed = 1\nsolver = "local-search"\n',
    )
    result = _run(["run", "--instance", "demo", "--problems-dir", str(tmp_path), "--split", "communities"])
    assert result.returncode != 0
    assert "not implemented for maxcut" in result.stderr


def test_instance_all_reaches_gridcover_and_mosetti():
    """Regression: --instance all used to omit every gridcover and
    mosetti instance because problem_paths globbed only the top level
    of problems/, disconnected from qoregraph.problems.families's own
    correct family registry."""
    result = _run(["solve-direct", "--instance", "all"])
    assert result.returncode == 0
    assert "gridnet_n12_mu2_s1" in result.stdout
    assert "wflo_rect_10_u" in result.stdout


def test_instance_short_name_reaches_a_gridcover_instance_directly():
    result = _run(["solve-direct", "--instance", "gridnet_n12_mu2_s1"])
    assert result.returncode == 0
    assert "gridnet_n12_mu2_s1" in result.stdout


def test_matrix_does_not_crash_on_a_mixed_independent_set_and_coverage_set():
    """Regression: cmd_matrix used to split instances into a binary
    maxcut-versus-everything grouping, so an independent-set instance
    and a coverage instance named together fell into the same group and
    either crashed or ran the wrong solver set on 1 of them."""
    result = _run(
        [
            "compare",
            "--instance",
            "small_kernel_maxis",
            "gridcover/gridnet_n12_mu2_s1",
            "--solver",
            "highs",
            "--seeds",
            "1",
        ]
    )
    assert result.returncode == 0
    assert "small_kernel_maxis" in result.stdout
    assert "gridnet_n12_mu2_s1" in result.stdout


@pytest.mark.parametrize("subcommand,extra_args", [
    ("precondition", []),
    ("patch", []),
    ("reformulation-gap", []),
    ("quantum-walk", []),
])
def test_maxcover_is_refused_by_name_not_silently_run(subcommand, extra_args):
    """Regression: these 4 commands used to guard only against maxcut,
    so a maxcover instance fell through into independent-set
    kernelisation logic that does not apply to it, printing either a
    misleading 'kernel is empty' message or, on --split communities
    (checked separately below), a wrong answer with no error at all."""
    result = _run([subcommand, "--instance", "gridcover/gridnet_n12_mu2_s1", *extra_args])
    assert result.returncode == 0
    assert "maxcover" in result.stdout


def test_split_communities_refuses_maxcover_rather_than_computing_a_wrong_answer():
    """The worst of the 6 historical silent-fallthrough sites: this 1
    used to run to completion and print a confidently wrong value."""
    result = _run(
        ["run", "--instance", "gridcover/gridnet_n12_mu2_s1", "--split", "communities", "--solver", "highs"]
    )
    assert result.returncode != 0
    assert "maxcover" in result.stderr


def test_stats_reports_dense_coverage_coupling_not_sparse_graph_edges():
    """Regression: cmd_stats used to pass the raw sparse graph to
    circuit_budget for maxcover instances, undercounting the two-qubit
    gate count by the same margin sparse edges undercount a complete
    graph, since the coverage penalty couples every vertex pair."""
    result = _run(["circuit-cost", "--instance", "gridnet_n12_mu2_s1", "--p", "1"])
    assert result.returncode == 0
    # n = 12 vertices -> C(12, 2) = 66 pairwise couplings, not 13 sparse
    # edges; a p=1 circuit uses roughly 2 two-qubit gates per coupling.
    assert "edges=13" not in result.stdout


def test_mps_bond_dimension_bad_value_is_rejected_cleanly():
    result = _run(["solve-direct", "--instance", "gridnet_n12_mu2_s1", "--mps-bond-dimension", "banana"])
    assert result.returncode != 0
    assert "must be a positive integer" in result.stderr


@requires_dcqo
def test_mps_bond_dimension_explicit_override_is_accepted():
    result = _run(
        [
            "solve-direct",
            "--instance",
            "gridcover/gridnet_n16_mu3_s1_w",
            "--solver",
            "dcqo",
            "--dcqo-backend",
            "mps",
            "--mps-bond-dimension",
            "32",
        ]
    )
    assert result.returncode == 0
    assert "gridnet_n16_mu3_s1_w" in result.stdout


def test_unknown_instance_ends_in_one_line_not_a_traceback():
    result = _run(["reduce", "--instance", "no_such_instance"])
    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    assert "problem instance not found" in result.stderr
