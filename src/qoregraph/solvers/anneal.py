"""Simulated annealing over a QUBO, the solver preconditioning targets.

Single-bit-flip Metropolis annealing: propose flipping 1 vertex's
membership, accept if it does not decrease the objective, accept a
decrease with probability exp(delta / T) otherwise, and cool T on a
geometric schedule. The best bitstring visited at any point is tracked
and returned, so a late unlucky
uphill-then-not-recovered move never loses a good answer already found.

This is the solver Recommendation 2's threshold is stated against:
preconditioned SA (started from a QAOA-informed bitstring, angle
training and correlator estimation counted in the total time) against
un-preconditioned SA (started from a uniformly random bitstring, same
sweep budget), compared on total time to reach the same target quality.
anneal_qubo takes an explicit start so both conditions call the same
function; precondition.py is what supplies the 2 different starts.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AnnealResult:
    """The outcome of 1 annealing run: the best bitstring found, its
    value, and the wall-clock time the run itself took (not including
    anything a caller does before or after calling anneal_qubo)."""

    chosen: frozenset
    value: float
    seconds: float
    sweeps: int


def anneal_qubo(
    qubo,
    start=None,
    sweeps: int = 500,
    initial_temperature: float = 2.0,
    final_temperature: float = 0.01,
    seed: int = 1,
) -> AnnealResult:
    """Anneal qubo.evaluate from start (or a random bitstring if start is None).

    1 sweep visits every vertex once, in a freshly shuffled order per
    sweep; temperature cools geometrically from initial_temperature to
    final_temperature over the run. Raises ValueError if sweeps < 1 or
    either temperature is not positive.
    """
    if sweeps < 1:
        raise ValueError(f"sweeps must be at least 1, got {sweeps}")
    if initial_temperature <= 0 or final_temperature <= 0:
        raise ValueError("both temperatures must be positive")

    started = time.perf_counter()
    rng = np.random.default_rng(seed)
    vertices = list(qubo.vertices)
    n = len(vertices)

    if start is None:
        current = {v for v in vertices if rng.random() < 0.5}
    else:
        current = set(start) & set(vertices)

    current_value = qubo.evaluate(current)
    best_chosen, best_value = set(current), current_value

    cooling = (final_temperature / initial_temperature) ** (1.0 / max(sweeps - 1, 1))
    temperature = initial_temperature

    for _ in range(sweeps):
        order = rng.permutation(n)
        for idx in order:
            v = vertices[idx]
            trial = set(current)
            if v in trial:
                trial.discard(v)
            else:
                trial.add(v)
            trial_value = qubo.evaluate(trial)
            delta = trial_value - current_value
            if delta >= 0 or rng.random() < np.exp(delta / temperature):
                current, current_value = trial, trial_value
                if current_value > best_value:
                    best_chosen, best_value = set(current), current_value
        temperature *= cooling

    elapsed = time.perf_counter() - started
    return AnnealResult(chosen=frozenset(best_chosen), value=best_value, seconds=elapsed, sweeps=sweeps)


__all__ = ["AnnealResult", "anneal_qubo"]
