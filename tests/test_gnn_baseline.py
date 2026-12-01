"""Cross-checks for the PI-GNN baseline (Schuetz, Brubaker, and
Katzgraber, Nature Machine Intelligence 4(4), 367-377, 2022).

This is a heuristic under active scientific dispute (see gnn_baseline.py's
own docstring), so no test here asserts it reaches, or fails to reach,
any particular quality bar in general. What is checked: training
improves the relaxed objective (not stuck or diverging),
the decoded candidate is always a valid subset of vertices, repair
still produces a feasible, maximal independent set regardless of what
PI-GNN itself proposed, determinism under a fixed seed, and the
device="cuda" guard raising a clear error rather than an obscure one on
a machine with no GPU, which is what this suite's own machine is.
"""

from __future__ import annotations

import networkx as nx
import pytest

torch = pytest.importorskip("torch", reason="pi-gnn needs the optional 'gnn' extra: pip install -e \".[gnn]\"")

from qoregraph.graphs import cut_value, is_independent_set, is_maximal_independent_set
from qoregraph.reduction.reformulate import penalty_qubo
from qoregraph.reduction.repair import repair_to_independent_set
from qoregraph.solvers.gnn_baseline import pi_gnn_solve
from qoregraph.solvers.maxcut import maxcut_qubo


def test_training_loss_improves_over_epochs():
    """The relaxed objective (loss_history, in this package's own
    maximising convention) must be higher at the end of training than
    at the start; if this fails, training itself is broken, independent
    of whether the final discrete answer is any good."""
    g = nx.erdos_renyi_graph(15, 0.3, seed=1)
    qubo = penalty_qubo(g)
    result = pi_gnn_solve(g, qubo, epochs=200, seed=1)
    assert result.loss_history[-1] > result.loss_history[0]


def test_loss_history_has_one_entry_per_epoch():
    g = nx.erdos_renyi_graph(10, 0.3, seed=1)
    qubo = penalty_qubo(g)
    result = pi_gnn_solve(g, qubo, epochs=50, seed=1)
    assert len(result.loss_history) == 50


@pytest.mark.parametrize("seed", range(5))
def test_decoded_candidate_is_a_valid_vertex_subset(seed):
    g = nx.erdos_renyi_graph(14, 0.3, seed=seed)
    qubo = penalty_qubo(g)
    result = pi_gnn_solve(g, qubo, epochs=100, seed=1)
    assert result.decoded <= frozenset(g.nodes)


@pytest.mark.parametrize("seed", range(5))
def test_repair_always_yields_a_feasible_maximal_independent_set(seed):
    """Whatever PI-GNN itself proposes, repair.repair_to_independent_set
    must still produce a feasible, maximal independent set: the same
    structural guarantee every other route in this package is held to,
    checked here regardless of PI-GNN's own decoded quality."""
    g = nx.erdos_renyi_graph(16, 0.3, seed=seed)
    qubo = penalty_qubo(g)
    result = pi_gnn_solve(g, qubo, epochs=150, seed=1)
    repaired = repair_to_independent_set(g, result.decoded)
    assert is_independent_set(g, repaired)
    assert is_maximal_independent_set(g, repaired)


def test_on_maxcut_qubo_decoded_is_already_a_feasible_cut():
    """Max-Cut carries no feasibility constraint at all: any vertex
    subset is already a valid cut, so no repair step applies, checked
    directly from the independent-set case above."""
    g = nx.erdos_renyi_graph(12, 0.35, seed=2)
    qubo = maxcut_qubo(g)
    result = pi_gnn_solve(g, qubo, epochs=150, seed=1)
    assert result.decoded <= frozenset(g.nodes)
    assert cut_value(g, result.decoded) == pytest.approx(qubo.evaluate(result.decoded))


def test_deterministic_under_a_fixed_seed():
    g = nx.erdos_renyi_graph(12, 0.3, seed=3)
    qubo = penalty_qubo(g)
    first = pi_gnn_solve(g, qubo, epochs=80, seed=7)
    second = pi_gnn_solve(g, qubo, epochs=80, seed=7)
    assert first.decoded == second.decoded
    assert first.loss_history == second.loss_history


def test_different_seeds_can_give_different_results():
    """A sanity check that the seed is wired to something
    (the random embedding layer's own initialisation), not silently
    ignored: not every pair of seeds must differ, but at least 1 of a
    handful should, or the seed parameter would be doing nothing.

    epochs=300, because this was checked
    first: at 60 epochs on this same graph, every 1 of 5 seeds decoded
    to the empty set (every node's probability stayed under the 0.5
    threshold, even though the continuous loss was still improving), a
    training-dynamics finding about this method, not a bug in
    this wrapper, and not a useful regime to build a diversity check
    on. 300 is the value found to give a non-trivial,
    seed-dependent decode on this graph; see gnn_baseline.py's own
    docstring and docs/notes.md for the fuller, measured account.
    """
    g = nx.erdos_renyi_graph(14, 0.3, seed=4)
    qubo = penalty_qubo(g)
    results = [pi_gnn_solve(g, qubo, epochs=300, seed=s).decoded for s in range(5)]
    assert len(set(results)) > 1


def test_cuda_requested_without_a_gpu_raises_a_clear_error():
    """This machine has no GPU (checked elsewhere in this
    session: no /dev/nvidia*, no nvidia-smi), so torch.cuda.is_available()
    is False here; requesting device='cuda' must raise a clear,
    actionable error rather than an obscure one from deep inside torch."""
    import torch

    if torch.cuda.is_available():
        pytest.skip("this test asserts the guard fires on a machine with no GPU; this machine has one")
    g = nx.path_graph(5)
    qubo = penalty_qubo(g)
    with pytest.raises(ValueError, match="cuda"):
        pi_gnn_solve(g, qubo, device="cuda")


def test_rejects_bad_hyperparameters():
    g = nx.path_graph(5)
    qubo = penalty_qubo(g)
    with pytest.raises(ValueError, match="epochs"):
        pi_gnn_solve(g, qubo, epochs=0)
    with pytest.raises(ValueError, match="hidden_dim"):
        pi_gnn_solve(g, qubo, hidden_dim=0)
    with pytest.raises(ValueError, match="num_layers"):
        pi_gnn_solve(g, qubo, num_layers=0)


def test_on_empty_graph():
    g = nx.Graph()
    qubo = penalty_qubo(g)
    result = pi_gnn_solve(g, qubo, epochs=10, seed=1)
    assert result.decoded == frozenset()
    assert result.loss_history == []


def test_missing_torch_raises_import_error_not_a_bare_call_success():
    """torch is imported lazily, inside pi_gnn_solve's own body, not at
    module level, specifically so importing qoregraph.solvers.gnn_baseline
    (and anything importing qoregraph.solvers generally) never requires
    torch to be installed; only calling pi_gnn_solve does. Checked
    directly with the standard, safe sys.modules patching idiom
    (setting the entry to None forces the next "import torch" to raise
    ImportError) rather than physically uninstalling or hiding the
    real package, and restored immediately after so no other test in
    the same process is affected. This is exactly the defect run.py's
    own _pi_gnn_decode wrapper was found to have in an earlier draft
    (it wrapped the wrong statement, the import of pi_gnn_solve itself,
    which always succeeds regardless of torch, rather than the call to
    it, where the real ImportError occurs) before being fixed.
    """
    import sys

    import networkx as nx

    from qoregraph.reduction.reformulate import penalty_qubo

    original = sys.modules.get("torch")
    sys.modules["torch"] = None
    try:
        g = nx.path_graph(5)
        qubo = penalty_qubo(g)
        with pytest.raises(ImportError):
            pi_gnn_solve(g, qubo, seed=1)
    finally:
        if original is not None:
            sys.modules["torch"] = original
        else:
            del sys.modules["torch"]
        import torch  # noqa: F401  (confirms the real module still imports after cleanup)
