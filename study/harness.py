"""Build items B4, B5, B6, and B7 of the calculation plan, in one file.

Nothing here modifies a qoregraph package module. The study penalty, the
normalisation, the reference oracle, the decode rule, the repair accounting,
and the resource count all live at the call site, and every one of them is
recorded in the row it affects.

Five stages the plan names as deciding the result before any physics enters
are fixed here and nowhere else:

- the penalty multiplier, as ``lambda = c * max_i w_i`` rather than the
  package default (``max_i w_i + 1``);
- the Hamiltonian scale, as division by ``S = max(max|h|, max|J|)``;
- the training budget, as one evaluation count handed to every trained backend;
- the decode rule, as one ``k`` across every backend;
- the repair stage, applied identically in every arm with the pre-repair value
  kept.
"""

import time

import networkx as nx

from qoregraph.graphs import node_weight, total_node_weight
from qoregraph.quantum.budget import circuit_budget
from qoregraph.quantum.ising import qubo_to_ising
from qoregraph.reduction.reformulate import QUBO, PENALTY_ROUTE
from qoregraph.reduction.repair import repair_to_independent_set
from qoregraph.solvers.baselines import greedy_weight_independent_set, highs_max_independent_set

# The study's own defaults. Every one of these is a value the plan says must be
# held identical across arms, so it is set once here and recorded per row.
STUDY_PENALTY_C = 4.0
STUDY_EVALUATIONS = 200
STUDY_DECODE_K = 64
STUDY_DEPTH = 1
STUDY_BOND_DIMENSION = 64
STUDY_TOTAL_TIME = 2.0
STUDY_TIME_STEP = 0.2
MAX_ENUMERATION_N = 24

TRAINED_BACKENDS = ("qaoa", "qaoa-layerwise", "adapt-qaoa", "qaoa-mps", "paulicorr")
QUANTUM_BACKENDS = ("qaoa", "qaoa-layerwise", "adapt-qaoa", "dcqo", "qaoa-mps", "paulicorr")


def max_weight(graph):
    """The largest node weight, or 0.0 on an empty graph."""
    if graph.number_of_nodes() == 0:
        return 0.0
    return max(node_weight(graph, v) for v in graph.nodes)


def study_qubo(graph, penalty_c=STUDY_PENALTY_C, normalise=True):
    """The study QUBO: multiplicative penalty, then optional normalisation.

    Args:
        graph: The subgraph to encode.
        penalty_c: The multiplier c in ``lambda = c * max_i w_i``.
        normalise: Divide every coefficient by ``S`` when True.

    Returns:
        A triple of the QUBO, the effective penalty, and the normalisation
        constant S (1.0 when normalise is False).
    """
    weights = {v: node_weight(graph, v) for v in graph.nodes}
    penalty = penalty_c * (max(weights.values()) if weights else 0.0)
    linear = dict(weights)
    quadratic = {frozenset((u, v)): -penalty for u, v in graph.edges}
    qubo = QUBO(
        vertices=frozenset(graph.nodes),
        linear=linear,
        quadratic=quadratic,
        route=PENALTY_ROUTE,
    )
    if not normalise:
        return qubo, penalty, 1.0
    model = qubo_to_ising(qubo)
    scale = max(
        max((abs(x) for x in model.h), default=0.0),
        max((abs(x) for x in model.J.values()), default=0.0),
    )
    if scale <= 0.0:
        return qubo, penalty, 1.0
    scaled = QUBO(
        vertices=qubo.vertices,
        linear={v: c / scale for v, c in linear.items()},
        quadratic={pair: c / scale for pair, c in quadratic.items()},
        route=PENALTY_ROUTE,
    )
    return scaled, penalty, scale


def signal_ratio(graph, penalty_c=STUDY_PENALTY_C):
    """The objective's share of the largest Hamiltonian coefficient.

    The instance-set schedule of control 4 uses ``total_time = 1 / signal_ratio``,
    so this is the quantity that sets the schedule per patch.
    """
    qubo, _, scale = study_qubo(graph, penalty_c=penalty_c, normalise=False)
    del qubo
    top = max_weight(graph)
    return (top / scale) if scale > 0 else 1.0


def patch_oracle(graph):
    """B6: the patch's certified optimum and its optimal manifold.

    Args:
        graph: The subgraph.

    Returns:
        A triple of the certified optimum weight, the manifold size (or None
        when the patch is too large to enumerate), and the certified set.
    """
    best = highs_max_independent_set(graph)
    optimum = total_node_weight(graph, best)
    if graph.number_of_nodes() > MAX_ENUMERATION_N:
        return optimum, None, best
    vertices = sorted(graph.nodes, key=repr)
    count = 0
    for mask in range(1 << len(vertices)):
        chosen = {vertices[i] for i in range(len(vertices)) if mask >> i & 1}
        if any(u in chosen and v in chosen for u, v in graph.edges):
            continue
        if abs(total_node_weight(graph, chosen) - optimum) < 1e-9:
            count += 1
    return optimum, count, best


def _solve_once(qubo, backend, seed, k, evaluations, decode_k, depth, chi, total_time, time_step):
    """Call one backend through its own entry point with the study budget."""
    if backend == "highs":
        return highs_max_independent_set(_graph_of(qubo)), 0
    if backend == "greedy-weight":
        return greedy_weight_independent_set(_graph_of(qubo)), 0
    if backend == "random":
        import random

        rng = random.Random(seed)
        vertices = sorted(qubo.vertices, key=repr)
        return frozenset(v for v in vertices if rng.random() < 0.5), 0
    if backend in ("dwave-tabu", "openjij-sa", "openjij-sqa"):
        from qoregraph.solvers.dispatch import solve_independent_set

        return solve_independent_set(_graph_of(qubo), backend, seed, qubit_budget=k), 0
    if backend in ("qaoa", "qaoa-layerwise"):
        from qoregraph.solvers.qaoa_solver import qaoa_solve_qubo

        chosen = qaoa_solve_qubo(
            qubo,
            seed=seed,
            p=depth,
            qubit_budget=k,
            max_evaluations=evaluations,
            top_k=decode_k,
            training="layerwise" if backend == "qaoa-layerwise" else "joint",
        )
        return qubo.decode_independent_set(chosen), evaluations
    if backend == "dcqo":
        from qoregraph.solvers.dispatch import _require_dcqo

        _require_dcqo()

        from qoregraph.solvers.dcqo_solver import dcqo_solve_qubo

        chosen = dcqo_solve_qubo(
            qubo,
            total_time=total_time,
            time_step=time_step,
            qubit_budget=k,
            top_k=decode_k,
        )
        return qubo.decode_independent_set(chosen), 0
    if backend == "adapt-qaoa":
        from qoregraph.solvers.adapt_solver import adapt_solve_qubo

        chosen = adapt_solve_qubo(
            qubo,
            max_evaluations_per_round=max(1, evaluations // 4),
            qubit_budget=k,
            top_k=decode_k,
        )
        return qubo.decode_independent_set(chosen), evaluations
    if backend == "qaoa-mps":
        from qoregraph.solvers.mps_solver import mps_qaoa_solve_qubo

        chosen = mps_qaoa_solve_qubo(
            qubo,
            seed=seed,
            p=depth,
            chi_max=chi,
            max_evaluations=evaluations,
            n_samples=decode_k,
        )
        return qubo.decode_independent_set(chosen), evaluations
    if backend == "paulicorr":
        from qoregraph.solvers.paulicorr_solver import paulicorr_solve_qubo

        chosen = paulicorr_solve_qubo(qubo, seed=seed, qubit_budget=k)
        return qubo.decode_independent_set(chosen), 0
    msg = f"unknown backend {backend!r}"
    raise ValueError(msg)


_GRAPH_CACHE = {}


def _graph_of(qubo):
    """The graph a QUBO encodes, rebuilt from its quadratic support."""
    graph = nx.Graph()
    graph.add_nodes_from(qubo.vertices)
    for pair in qubo.quadratic:
        u, v = tuple(pair)
        graph.add_edge(u, v)
    for v, w in qubo.linear.items():
        graph.nodes[v]["weight"] = w
    return graph


def run_cell(
    graph,
    backend,
    *,
    seed=1,
    penalty_c=STUDY_PENALTY_C,
    normalise=True,
    evaluations=STUDY_EVALUATIONS,
    decode_k=STUDY_DECODE_K,
    depth=STUDY_DEPTH,
    chi=STUDY_BOND_DIMENSION,
    schedule_setting="fixed",
    total_time=STUDY_TOTAL_TIME,
    time_step=STUDY_TIME_STEP,
    oracle=None,
):
    """B4: one backend on one patch, under the study budget, fully accounted.

    Every backend is called through this one function, so no backend runs at
    its own defaults anywhere in the study.

    Args:
        graph: The patch, with node weights.
        backend: The backend name.
        seed: Seed handed to the backend.
        penalty_c: The penalty multiplier.
        normalise: Divide the Hamiltonian by S before building a circuit.
        evaluations: The training budget handed to every trained backend.
        decode_k: The decode k handed to every sampling backend.
        depth: QAOA depth.
        chi: Bond dimension for the matrix-product-state route.
        schedule_setting: "fixed" or "instance-set".
        total_time: Schedule total time when the setting is fixed.
        time_step: Trotter step.
        oracle: A pre-computed (optimum, manifold_size, set) triple, or None.

    Returns:
        A dictionary of every measured quantity for the row.
    """
    if schedule_setting == "instance-set":
        ratio = signal_ratio(graph, penalty_c=penalty_c)
        total_time = 1.0 / ratio if ratio > 0 else total_time
        time_step = total_time / 10.0

    qubo, penalty, scale = study_qubo(graph, penalty_c=penalty_c, normalise=normalise)
    k = graph.number_of_nodes()
    optimum, manifold_size, _ = oracle if oracle is not None else patch_oracle(graph)

    started = time.perf_counter()
    raw, used = _solve_once(
        qubo, backend, seed, k, evaluations, decode_k, depth, chi, total_time, time_step
    )
    elapsed = time.perf_counter() - started

    pre_weight = total_node_weight(graph, raw)
    repaired = repair_to_independent_set(graph, raw)
    post_weight = total_node_weight(graph, repaired)
    removed = len(set(raw) - set(repaired))
    feasible = not any(u in repaired and v in repaired for u, v in graph.edges)

    budget = circuit_budget(graph, p=depth)
    return {
        "penalty_effective": penalty,
        "normalisation_S": scale,
        "best_value": post_weight,
        "ratio": (post_weight / optimum) if optimum > 0 else "",
        "certified_optimum": optimum,
        "manifold_size": "" if manifold_size is None else manifold_size,
        "feasible": int(feasible),
        "repair_pre_weight": pre_weight,
        "repair_post_weight": post_weight,
        "repair_removed": removed,
        "repair_rounds": 1,
        "evaluations_used": used,
        "wallclock_seconds": elapsed,
        "qubits": k,
        "two_qubit_gates_per_layer": graph.number_of_edges(),
        "two_qubit_gates_total": budget.two_qubit_gates,
        "circuit_depth": budget.two_qubit_depth,
        "evolution_time": total_time if backend == "dcqo" else "",
        "accepted": repaired,
        "total_time": total_time,
        "time_step": time_step,
        "schedule_setting": schedule_setting,
    }
