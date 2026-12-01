"""D-Wave's tabu search, via the open-source dwave-samplers package, as a
solver backend for any qoregraph QUBO-shaped objective.

Tabu search (Glover, ORSA Journal on Computing 1(3), 1989, 190-206) is a
local-search metaheuristic: at each step, move to the best neighbour
not on a short-term "tabu" list of recently visited moves, even if that
neighbour is worse than the current point, which is what lets it escape
a local optimum a strict hill-climber (qoregraph.solvers.baselines's own
greedy, or a naive accept-only-if-improving local search) cannot leave.
dwave-samplers' own C++ implementation (TabuSampler) is the same one
Dupont, Oberoi, and Sundar cite for their own classical baseline
comparisons (arXiv:2502.18570, via the MQLib-adjacent tabu literature)
and the same family of solver the GridIQ report benchmarks against.

This module wraps that sampler behind the same interface
qoregraph.solvers.anneal.anneal_qubo already exposes (an AnnealResult:
chosen, value, seconds), so a caller can substitute this solver for
simulated annealing without changing anything else: dwave-samplers'
own dimod-based sample_qubo already accepts arbitrary hashable variable
labels directly (checked: a kernel carrying both
plain integer vertex labels and reduce.py's own ("__fold__", n) fold-
vertex tuples was sampled without error, unlike qoregraph.solvers.
openjij_solver, whose underlying library sorts labels internally and
raises on a mixed-type label set; see that module's own docstring for
the fix this module did not need).

The sign convention: dwave-samplers, like the wider D-Wave Ocean SDK,
minimises sum_{i,j} Q[i,j] x_i x_j, while every qoregraph QUBO-shaped
object maximises linear[i] x_i + quadratic[(i,j)] x_i x_j (offset
aside, which does not change which x maximises or minimises anything).
Negating every coefficient when building Q turns "maximise
qubo.evaluate" into exactly "minimise sum Q[i,j] x_i x_j", so the
sampler's own minimiser is qoregraph's own maximiser; the returned value
is nonetheless qoregraph's own qubo.evaluate on the winning bitstring,
not a sign-flipped read of the sampler's reported energy, so it is
directly comparable to every other solver's own reported value.
"""

from __future__ import annotations

from qoregraph.parameters import ANNEAL_NUM_READS

import time

from qoregraph.solvers.anneal import AnnealResult


def _qubo_dict(qubo) -> dict:
    """Q[(i, i)] = -linear[i], Q[(i, j)] = -quadratic[(i, j)] for i != j:
    the D-Wave Ocean SDK's own Q-matrix convention, negated so that
    minimising it is exactly maximising qubo.evaluate."""
    q = {(v, v): -c for v, c in qubo.linear.items()}
    for pair, c in qubo.quadratic.items():
        u, v = tuple(pair)
        q[(u, v)] = -c
    return q


def dwave_tabu_solve(
    qubo,
    num_reads: int = ANNEAL_NUM_READS,
    timeout_ms: int = 20,
    seed: int = 1,
) -> AnnealResult:
    """Solve qubo with D-Wave's tabu search (dwave.samplers.TabuSampler).

    num_reads independent tabu searches are run (each with its own
    random start, internally to the sampler); the best (highest
    qubo.evaluate) among them is returned. timeout_ms bounds a single
    read's own search time (the underlying TabuSampler.sample's own
    default, 20ms; an earlier draft of this function defaulted to
    1000ms, 50 times more generous than the library's own choice, which
    measured as a 20-second call for a 20-read, 12-vertex instance
    where 20ms measured under half a second for the same instance and
    reached the same value, so the smaller default was adopted, not
    merely accepted). Per the library's own documentation, a run that
    hits its timeout (rather than converging or exhausting num_restarts
    first) is not guaranteed bit-for-bit reproducible under a fixed
    seed, because the clock, not the seed alone, decides when the
    search stops; this is stated here rather than silently assumed
    away, and test_dwave_tabu.py's own reproducibility check is scoped
    to a timeout small enough, and instances small enough, that this
    was not observed in practice.

    Raises
    ------
    ValueError
        If num_reads < 1 or timeout_ms < 1.
    """
    if num_reads < 1:
        raise ValueError(f"num_reads must be at least 1, got {num_reads}")
    if timeout_ms < 1:
        raise ValueError(f"timeout_ms must be at least 1, got {timeout_ms}")

    from dwave.samplers import TabuSampler

    started = time.perf_counter()
    vertices = list(qubo.vertices)
    if not vertices:
        return AnnealResult(chosen=frozenset(), value=qubo.evaluate(frozenset()), seconds=0.0, sweeps=0)

    q = _qubo_dict(qubo)
    sampler = TabuSampler()
    response = sampler.sample_qubo(q, num_reads=num_reads, seed=seed, timeout=timeout_ms)

    best_chosen, best_value = None, None
    for sample in response.samples():
        chosen = frozenset(v for v in vertices if sample.get(v, 0) == 1)
        value = qubo.evaluate(chosen)
        if best_value is None or value > best_value:
            best_chosen, best_value = chosen, value

    elapsed = time.perf_counter() - started
    return AnnealResult(chosen=best_chosen, value=best_value, seconds=elapsed, sweeps=num_reads)


__all__ = ["dwave_tabu_solve"]
