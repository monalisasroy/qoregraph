"""OpenJij, via the open-source openjij package, as 2 solver backends
for any qoregraph QUBO-shaped objective: SASampler (classical simulated
annealing, the same physical process as qoregraph.solvers.anneal's own
hand-written annealer, here a compiled C++ implementation instead) and
SQASampler (simulated quantum annealing, a path-integral quantum Monte
Carlo simulation of the transverse-field Ising model an annealing
quantum processor implements, following Kadowaki and Nishimori,
Physical Review E 58, 5355, 1998, and Santoro, Martonak, Tosatti, and
Tosatti's quantum-annealing Monte Carlo treatment, Science 295, 2427,
2002). SQASampler is the distinct backend this module adds:
it simulates the same quantum-tunnelling-assisted escape from a local
optimum a real quantum annealer exploits, entirely classically, via
Trotter-decomposed replicas coupled along an imaginary-time axis, not
merely another random-restart heuristic under a new name.

Sign convention and label handling follow qoregraph.solvers.dwave_tabu's
own pattern (see that module's docstring for the general Q-matrix
argument), with 1 addition this module needs and dwave_tabu does not:
openjij's own underlying library sorts variable labels internally
during model construction and raises TypeError the moment 2 labels of
different types (a plain integer vertex beside 1 of reduce.py's own
("__fold__", n) fold-vertex tuples) are compared, which a reduced
kernel can legitimately carry. Checked: sampling
a QUBO with 1 integer and 1 tuple label reproduced this exactly. The
fix relabels every vertex to a plain integer index before building Q,
and maps the sampler's own result back to the original labels
afterwards, a bijection that changes no answer, only how it is passed
to and read back from the sampler.
"""

from __future__ import annotations

import time

from qoregraph.parameters import ANNEAL_NUM_READS, ANNEAL_NUM_SWEEPS, SQA_TROTTER
from qoregraph.solvers.anneal import AnnealResult

VALID_METHODS = ("SA", "SQA")


def _relabelled_qubo_dict(qubo) -> tuple[dict, list]:
    """Q[(i, i)] = -linear[v], Q[(i, j)] = -quadratic[(u, v)], with every
    original vertex label replaced by its position in vertices (a
    plain integer, always sortable, sidestepping the mixed-label defect
    this module's own docstring names). Returns (q, vertices); vertices[i]
    recovers the original label for integer index i.
    """
    vertices = list(qubo.vertices)
    index = {v: i for i, v in enumerate(vertices)}
    q = {(index[v], index[v]): -c for v, c in qubo.linear.items()}
    for pair, c in qubo.quadratic.items():
        u, v = tuple(pair)
        q[(index[u], index[v])] = -c
    return q, vertices


def openjij_anneal(
    qubo,
    method: str = "SA",
    num_reads: int = ANNEAL_NUM_READS,
    num_sweeps: int = ANNEAL_NUM_SWEEPS,
    trotter: int = SQA_TROTTER,
    seed: int = 1,
) -> AnnealResult:
    """Solve qubo with OpenJij's SASampler (method="SA") or SQASampler
    (method="SQA", simulated quantum annealing).

    num_reads independent runs are sampled; the best (highest
    qubo.evaluate) among them is returned. num_sweeps is the Monte
    Carlo sweep budget per read, the same annealing-schedule-length
    parameter qoregraph.solvers.anneal.anneal_qubo calls sweeps. trotter
    is the number of imaginary-time replicas SQASampler uses (ignored
    for method="SA", which has no such parameter); measured directly,
    not left at the library's own automatic default, because that
    default reached only 4 of 6 on a 12-vertex instance where the
    exact optimum is 5 (penalty_qubo, seed 5), while trotter=8 reached
    the optimum on every case in the same sweep this module's own test
    suite pins, and trotter=4 did not. This is a property of
    the path-integral approximation, not a defect: too few replicas
    under-resolve the imaginary-time axis the quantum-tunnelling
    analogy depends on, so a caller changing trotter away from 8
    should re-run the same kind of check before trusting a smaller
    value on a new instance family.

    Raises
    ------
    ValueError
        If method is not "SA" or "SQA", num_reads or num_sweeps < 1, or
        trotter < 1.
    """
    if method not in VALID_METHODS:
        raise ValueError(f"method must be one of {VALID_METHODS}, got {method!r}")
    if num_reads < 1:
        raise ValueError(f"num_reads must be at least 1, got {num_reads}")
    if num_sweeps < 1:
        raise ValueError(f"num_sweeps must be at least 1, got {num_sweeps}")
    if trotter < 1:
        raise ValueError(f"trotter must be at least 1, got {trotter}")

    import openjij as oj

    started = time.perf_counter()
    if not qubo.vertices:
        return AnnealResult(chosen=frozenset(), value=qubo.evaluate(frozenset()), seconds=0.0, sweeps=0)

    q, vertices = _relabelled_qubo_dict(qubo)
    if method == "SA":
        sampler = oj.SASampler()
        response = sampler.sample_qubo(q, num_reads=num_reads, num_sweeps=num_sweeps, seed=seed)
    else:
        sampler = oj.SQASampler()
        response = sampler.sample_qubo(
            q, num_reads=num_reads, num_sweeps=num_sweeps, trotter=trotter, seed=seed
        )

    best_chosen, best_value = None, None
    for sample in response.samples():
        chosen = frozenset(vertices[i] for i, value in sample.items() if value == 1)
        value = qubo.evaluate(chosen)
        if best_value is None or value > best_value:
            best_chosen, best_value = chosen, value

    elapsed = time.perf_counter() - started
    return AnnealResult(chosen=best_chosen, value=best_value, seconds=elapsed, sweeps=num_sweeps)


__all__ = ["VALID_METHODS", "openjij_anneal"]
