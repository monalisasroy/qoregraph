"""The problem-family registry: one declarative record per instance
SOURCE, the axis qoregraph.problems.classes does not cover.

classes.py answers "what mathematical problem is this" (MWIS, MaxCut,
MaxClique, ...), the same question regardless of which graph is handed
in. This module answers a different question: "where did the graph come
from, and how do I enumerate or generate one." Mosetti grids, Erdos-
Renyi random graphs, and the CATS winner-determination ladder (wdp/) are
three different answers to that second question for the SAME problem
class (mwis); gridcover is a 4th answer for a different problem class
(maxcover); conflating the instance-source and problem-type axes is
exactly what made "ALL problems" ambiguous before this module existed;
a reader had to guess whether it meant every problem TYPE or every
instance SOURCE.

Two kinds of family, because they are loaded two different ways:

  COMMITTED   Instances exist as files on disk, registered as TOML
              (mosetti, wdp). list_instances() reads the directory;
              load() goes through qoregraph.problems.instances.load_problem,
              unchanged.
  PARAMETRIC  Instances are generated on demand from parameters, not
              stored (erdos-renyi). list_instances() has nothing to
              enumerate; ALL expands over a stated default parameter
              grid instead (default_sweep_params), named on the record
              so "ALL" has one meaning, not a guess at generation time.

problems/random/ is deliberately absent from this registry: its
generator produces a raw Ising instance (fields and couplings drawn
directly), not a graph with an independent-set structure, so it is not
a member of the same family axis as the other three and does not fit
this registry's load() contract (graph in, repaired independent set
out). family_spec refuses an unregistered name with the allowed set
named in the message, which is the refusal point; not silently
excluded here, but also not given its own bespoke error, since the
ordinary "unknown family" message already names the reason accurately.
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass, field
from typing import Callable

import networkx as nx


@dataclass(frozen=True)
class ProblemFamilySpec:
    name: str
    kind: str  # "committed" or "parametric"
    description: str
    problem_type: str  # the qoregraph.problems.classes name this family's graphs are read as
    list_instances: Callable[[], list[str]]
    load: Callable[..., nx.Graph]
    default_sweep_params: dict = field(default_factory=dict)
    note: str = ""


def _mosetti_instances() -> list[str]:
    root = pathlib.Path(__file__).resolve().parents[3] / "problems" / "mosetti"
    return sorted(p.stem for p in root.glob("*.toml"))


def _load_mosetti(name: str, **_kwargs) -> nx.Graph:
    from qoregraph.problems.instances import load_problem
    return load_problem(f"problems/mosetti/{name}.toml").build_graph()


def _wdp_instances() -> list[str]:
    root = pathlib.Path(__file__).resolve().parents[3] / "problems"
    return sorted(p.stem for p in root.glob("cats_*_mwis.toml"))


def _load_wdp(name: str, **_kwargs) -> nx.Graph:
    from qoregraph.problems.instances import load_problem
    return load_problem(f"problems/{name}.toml").build_graph()


def _erdos_renyi_instances() -> list[str]:
    return []  # parametric: nothing committed to enumerate


def _load_erdos_renyi(n: int, density: float = 0.3, seed: int = 1, **_kwargs) -> nx.Graph:
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "problems" / "erdos-renyi"))
    from generate_erdos_renyi import erdos_renyi_mwis_graph
    return erdos_renyi_mwis_graph(n, density, seed=seed).graph


def _gridcover_instances() -> list[str]:
    root = pathlib.Path(__file__).resolve().parents[3] / "problems" / "gridcover"
    return sorted(p.stem for p in root.glob("gridnet_*.toml"))


def _load_gridcover(name: str, **_kwargs) -> nx.Graph:
    from qoregraph.problems.instances import load_problem
    return load_problem(f"problems/gridcover/{name}.toml").build_graph()


PROBLEM_FAMILY_SPECS: dict[str, ProblemFamilySpec] = {
    spec.name: spec
    for spec in (
        ProblemFamilySpec(
            name="mosetti",
            kind="committed",
            description="Wind-farm siting as MWIS: King's-graph adjacency on a Mosetti grid, "
                        "weighted (Jensen/Katic wake-informed) or unweighted",
            problem_type="mwis",
            list_instances=_mosetti_instances,
            load=_load_mosetti,
            note="see problems/mosetti/PROVENANCE.md for the certified optimum of every committed instance",
        ),
        ProblemFamilySpec(
            name="wdp",
            kind="committed",
            description="CATS winner-determination ladder: bid conflicts, a union of cliques, "
                        "one clique per shared good",
            problem_type="mwis",
            list_instances=_wdp_instances,
            load=_load_wdp,
            note="see problems/wdp/PROVENANCE.md; this is the methodology testbed family, not wind-farm data",
        ),
        ProblemFamilySpec(
            name="erdos-renyi",
            kind="parametric",
            description="Random Erdos-Renyi graphs at a swept edge probability, i.i.d. uniform "
                        "node weights; density interpolates between mosetti's sparsity and wdp's",
            problem_type="mwis",
            list_instances=_erdos_renyi_instances,
            load=_load_erdos_renyi,
            default_sweep_params={"n": [20, 40, 80], "density": [0.1, 0.3, 0.5], "seed": [1, 2, 3]},
            note="ALL expands over default_sweep_params, not a file listing, since nothing is committed to disk",
        ),
        ProblemFamilySpec(
            name="gridcover",
            kind="committed",
            description="Synthetic meshed power-network topology for budgeted maximum coverage: a "
                        "random spanning tree plus a controlled number of redundant lines (the "
                        "cyclomatic number mu), not a literal square lattice",
            problem_type="maxcover",
            list_instances=_gridcover_instances,
            load=_load_gridcover,
            note="see problems/gridcover/PROVENANCE.md; unweighted (edge weight defaults to 1.0), "
                 "so coverage here maximises the number of covered lines",
        ),
    )
}

FAMILY_NAMES = tuple(PROBLEM_FAMILY_SPECS)


def family_spec(name: str) -> ProblemFamilySpec:
    try:
        return PROBLEM_FAMILY_SPECS[name]
    except KeyError:
        raise ValueError(f"family must be one of {FAMILY_NAMES}, got {name!r}") from None


__all__ = ["ProblemFamilySpec", "PROBLEM_FAMILY_SPECS", "FAMILY_NAMES", "family_spec"]
