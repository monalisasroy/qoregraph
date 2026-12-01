"""Erdos-Renyi random MWIS instances: a synthetic, structurally-neutral
graph family, positioned deliberately between the two structural
extremes this repository already has. CATS winner-determination
(problems/wdp/) is a union of cliques, dense and globally coupled.
Mosetti grids (problems/mosetti/) are sparse, bounded-degree, and
geometric. Erdos-Renyi at a swept edge probability p interpolates
density continuously between them with no geometric or auction
structure at all, which is the point: it isolates density itself as a
variable, separate from the structural family it comes attached to in
the other two.

Node weights: drawn i.i.d. uniform on [1, 10], seeded, so an instance is
fully reproducible from (n, p, seed) alone.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np


@dataclass(frozen=True)
class ErdosRenyiInstance:
    graph: nx.Graph
    n: int
    p: float
    seed: int


def erdos_renyi_mwis_graph(n: int, p: float, seed: int = 1,
                            weight_low: float = 1.0, weight_high: float = 10.0) -> ErdosRenyiInstance:
    g = nx.erdos_renyi_graph(n, p, seed=seed)
    rng = np.random.default_rng(seed)
    for v in g.nodes:
        g.nodes[v]["weight"] = round(float(rng.uniform(weight_low, weight_high)), 6)
    return ErdosRenyiInstance(graph=g, n=n, p=p, seed=seed)


__all__ = ["erdos_renyi_mwis_graph", "ErdosRenyiInstance"]
