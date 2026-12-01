"""Protein-complex detection on a synthetic interaction network.

The master document's own choice of public adjacent domain: STRING for
the confidence-weighted protein-protein interaction network, CORUM and
CYC2008 for the recovered-complex ground truth, maximum-weight clique
as the fit, since a protein complex is a dense, mutually
interacting, high-confidence cluster of proteins.

The package holds no real STRING, CORUM, or CYC2008 data.
load_string_links and load_complex_catalogue read the file formats
those databases use, and both are checked against files written by
hand in the documented format. generate_synthetic_ppi_network stands in for
a downloaded STRING graph and a CORUM catalogue together, with a known
planted ground truth, so the whole recovery and scoring path is
exercised without either file.

A architectural choice, stated rather than silently made: STRING
confidence is an edge weight (the confidence of 1 interaction),
not a vertex weight, and this package's kernelisation rules and MWIS-based
MWCL engine are derived and verified for vertex-weighted independent set
and clique, not edge-weighted clique, which is a different combinatorial
problem the package has not derived reduction theory for. Rather than
invent an unverified extension, this module thresholds the confidence-
weighted network to an unweighted high-confidence graph (keep an edge
only above a cutoff), a standard technique in practice for STRING-based
complex detection, and then reuses qoregraph.pipeline.solve's existing,
already-verified unweighted MAXCL path unchanged.

Identifier namespaces: STRING uses its own external identifiers, and
CORUM uses UniProt accessions, so a real run needs the STRING alias
file to map 1 to the other before scoring; score_modules_against_catalogue
compares whatever identifier sets it is given and does not itself
translate a namespace.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

from scipy.optimize import linear_sum_assignment

import networkx as nx

from qoregraph.pipeline import solve

DEFAULT_CONFIDENCE_CUTOFF = 0.7


@dataclass(frozen=True)
class SyntheticComplexInstance:
    """A synthetic confidence-weighted network with known planted complexes.

    graph carries a "confidence" edge attribute in [0, 1]; complexes is
    the ground truth this instance was built from, disjoint vertex sets,
    each a fully connected, high-confidence planted clique before
    background edges were added.
    """

    graph: nx.Graph
    complexes: list


def generate_synthetic_ppi_network(
    n_complexes: int = 4,
    complex_size_range: tuple = (4, 8),
    background_n: int = 30,
    background_density: float = 0.08,
    complex_confidence_range: tuple = (0.75, 0.99),
    background_confidence_range: tuple = (0.05, 0.45),
    seed: int = 1,
) -> SyntheticComplexInstance:
    """Build a synthetic confidence-weighted network: n_complexes disjoint
    planted cliques (the ground truth), embedded in background_n further
    vertices connected by sparse, low-confidence noise edges.

    Every planted complex is a complete subgraph on its own vertices,
    with confidence drawn uniformly from complex_confidence_range on
    each of its internal edges; background edges (among any vertices,
    complex members included) are drawn independently with probability
    background_density and confidence from background_confidence_range.
    A background edge landing on 2 complex-member vertices already
    connected by a planted edge is not re-drawn, so a planted
    edge's high confidence is never overwritten by a low one.

    Raises
    ------
    ValueError
        If n_complexes < 1, complex_size_range is not a valid (low,
        high) pair with low >= 2, or background_density is not in
        [0, 1].
    """
    if n_complexes < 1:
        raise ValueError(f"n_complexes must be at least 1, got {n_complexes}")
    low, high = complex_size_range
    if low < 2 or high < low:
        raise ValueError(f"complex_size_range must have 2 <= low <= high, got {complex_size_range}")
    if not 0.0 <= background_density <= 1.0:
        raise ValueError(f"background_density must lie in [0, 1], got {background_density}")

    rng = random.Random(seed)
    graph = nx.Graph()
    complexes: list = []
    next_id = 0

    for _ in range(n_complexes):
        size = rng.randint(low, high)
        members = list(range(next_id, next_id + size))
        next_id += size
        graph.add_nodes_from(members)
        for i, u in enumerate(members):
            for v in members[i + 1 :]:
                confidence = rng.uniform(*complex_confidence_range)
                graph.add_edge(u, v, confidence=confidence)
        complexes.append(frozenset(members))

    background_start = next_id
    graph.add_nodes_from(range(background_start, background_start + background_n))
    all_vertices = list(graph.nodes)
    for i, u in enumerate(all_vertices):
        for v in all_vertices[i + 1 :]:
            if graph.has_edge(u, v):
                continue
            if rng.random() < background_density:
                confidence = rng.uniform(*background_confidence_range)
                graph.add_edge(u, v, confidence=confidence)

    return SyntheticComplexInstance(graph=graph, complexes=complexes)


def threshold_by_confidence(graph: nx.Graph, cutoff: float = DEFAULT_CONFIDENCE_CUTOFF) -> nx.Graph:
    """The unweighted high-confidence subgraph: keep an edge only if its
    confidence attribute is at least cutoff, drop confidence itself
    (the result is unweighted, matching reduce_complexes's use of the
    unweighted MAXCL path).

    Raises
    ------
    ValueError
        If cutoff is not in [0, 1].
    """
    if not 0.0 <= cutoff <= 1.0:
        raise ValueError(f"cutoff must lie in [0, 1], got {cutoff}")
    kept = nx.Graph()
    kept.add_nodes_from(graph.nodes)
    for u, v, data in graph.edges(data=True):
        if data.get("confidence", 0.0) >= cutoff:
            kept.add_edge(u, v)
    return kept


def reduce_complexes(graph: nx.Graph, cutoff: float = DEFAULT_CONFIDENCE_CUTOFF, solver: str = "highs"):
    """Threshold graph by confidence, then find the largest high-confidence
    clique through this package's existing, already-verified unweighted
    MAXCL path (reduce, reformulate, repair, on the complement).

    Returns the pipeline.RunResult directly; result.solution is the
    detected complex's vertex set.
    """
    thresholded = threshold_by_confidence(graph, cutoff)
    return solve(thresholded, problem="maxcl", solver=solver)


def jaccard_similarity(a, b) -> float:
    """|a intersect b| / |a union b|; 1.0 for identical sets, 0.0 for disjoint."""
    a, b = set(a), set(b)
    if not a and not b:
        return 1.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def evaluate_recovery(detected, ground_truth_complexes) -> dict:
    """The best (highest-Jaccard) ground-truth complex match for detected,
    and that score, so a caller can judge recovery quality without
    assuming which planted complex, if any, detected was meant to be.
    """
    if not ground_truth_complexes:
        return {"best_match": None, "jaccard": 0.0}
    scored = [(jaccard_similarity(detected, complex_), complex_) for complex_ in ground_truth_complexes]
    best_score, best_complex = max(scored, key=lambda pair: pair[0])
    return {"best_match": best_complex, "jaccard": best_score}


# --- real file formats: STRING links, CORUM catalogue -----------------------

# Column-name spellings the CORUM subunit-list field has carried across
# releases; tried in order when the caller does not name the column
# directly. Format observations, not a mathematical claim, so this list
# is not independently re-derived the way a reduction rule is; the tests
# check the parser reads whichever spelling a given fixture file uses.
CORUM_MEMBER_COLUMNS = (
    "subunits(UniProt IDs)",
    "subunits_uniprot_id",
    "subunits.UniProt.IDs.",
    "subunits(uniprot ids)",
)


def _looks_like_int(token: str) -> bool:
    try:
        int(token)
        return True
    except ValueError:
        return False


def load_string_links(path, threshold: int, weight_map: dict | None = None) -> tuple:
    """Read a STRING protein.links file into a 0-indexed graph.

    The file is whitespace-separated with a header; the first 2 columns
    are protein identifiers and the last is the combined confidence
    score, an integer from 0 to 1000. An edge is kept only when its
    score is at least threshold, and carries a "confidence" attribute,
    the score divided by 1000, so the graph composes directly with
    threshold_by_confidence and reduce_complexes exactly as
    generate_synthetic_ppi_network's output does: threshold here is a
    load-time floor (real STRING files are large, so filtering early is
    worth doing), and a caller is free to apply an equal or stricter
    cutoff downstream through reduce_complexes without needing a
    separate code path for real data. Vertices are relabelled to
    integers 0..n-1 so the rest of this package's graph functions apply
    unchanged; the returned map sends each integer back to its STRING
    identifier. Node weight, when weight_map is given, comes from it,
    keyed by STRING identifier, defaulting to 1.0.

    Raises
    ------
    ValueError
        If threshold is negative, or if no usable data line is found.
    """
    if threshold < 0:
        raise ValueError(f"threshold must be non-negative, got {threshold}")
    path = Path(path)
    index: dict = {}
    edges: list = []

    def resolve(name: str) -> int:
        if name not in index:
            index[name] = len(index)
        return index[name]

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) < 3 or not _looks_like_int(fields[-1]):
            continue  # a header line, or anything else not a score row
        score = int(fields[-1])
        if score < threshold:
            continue
        u, v = resolve(fields[0]), resolve(fields[1])
        if u != v:
            edges.append((u, v, score / 1000.0))

    if not index:
        raise ValueError(f"{path}: no usable STRING links data line found")

    graph = nx.Graph()
    labels = {i: name for name, i in index.items()}
    for i in range(len(index)):
        weight = 1.0 if weight_map is None else float(weight_map.get(labels[i], 1.0))
        graph.add_node(i, weight=weight)
    for u, v, confidence in edges:
        graph.add_edge(u, v, confidence=confidence)
    return graph, labels


def _corum_member_column_index(header: list, members_column: str | None) -> int:
    if members_column is not None:
        return header.index(members_column)
    lowered = [h.strip().lower() for h in header]
    for candidate in CORUM_MEMBER_COLUMNS:
        if candidate.lower() in lowered:
            return lowered.index(candidate.lower())
    raise ValueError(
        f"no members column found among {header!r}; pass members_column explicitly "
        f"or extend CORUM_MEMBER_COLUMNS"
    )


def load_complex_catalogue(
    path,
    members_column: str | None = None,
    delimiter: str = "\t",
    id_separator: str = ";",
    organism: str | None = None,
    organism_column: str = "Organism",
) -> list:
    """Read a curated complex catalogue in the CORUM column layout.

    The file is delimited with a header row. The members column holds
    each complex's subunit identifiers, joined by id_separator; when
    members_column is not given, the known CORUM spellings in
    CORUM_MEMBER_COLUMNS are tried in order. When organism is given and
    an organism column is present, only that organism's complexes are
    kept. A complex with fewer than 2 members is dropped, since it
    carries no clique for the recovery path to match against.

    Raises
    ------
    ValueError
        If the file is empty or no members column can be found.
    """
    path = Path(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"{path}: empty catalogue file")
    header = lines[0].split(delimiter)
    member_idx = _corum_member_column_index(header, members_column)
    organism_idx = header.index(organism_column) if organism_column in header else None

    catalogue: list = []
    for raw in lines[1:]:
        if not raw.strip():
            continue
        fields = raw.split(delimiter)
        if member_idx >= len(fields):
            continue
        if organism is not None and organism_idx is not None:
            if fields[organism_idx].strip() != organism:
                continue
        members = {m.strip() for m in fields[member_idx].split(id_separator) if m.strip()}
        if len(members) >= 2:
            catalogue.append(members)
    return catalogue


def overlap_score(a, b) -> float:
    """(|a intersect b|)^2 / (|a| times |b|): the overlap measure the
    complex-prediction literature (Bader and Hogue's original criterion,
    reused by ClusterONE and others) uses for matching a predicted
    module against a reference complex, distinct from Jaccard.
    """
    a, b = set(a), set(b)
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return (inter * inter) / (len(a) * len(b))


def score_modules_against_catalogue(modules: list, catalogue: list, match_threshold: float = 0.25) -> dict:
    """Score a list of recovered modules against a reference catalogue.

    A module matches a reference complex when their overlap_score is at
    least match_threshold. Recall is the fraction of reference complexes
    matched by some module; precision is the fraction of modules
    matching some reference; f1 is their harmonic mean. The maximum
    matching ratio is the total overlap score of a maximum-weight
    1-to-1 matching between modules and complexes (via the Hungarian
    algorithm, scipy.optimize.linear_sum_assignment), divided by the
    number of reference complexes; this is the headline measure
    ClusterONE reports, more informative than recall or precision alone
    because it accounts for how good each match is, not only whether 1
    exists.
    """
    modules = [set(m) for m in modules if len(m) >= 2]
    catalogue = [set(c) for c in catalogue if len(c) >= 2]
    if not modules or not catalogue:
        return {
            "modules": len(modules),
            "complexes": len(catalogue),
            "recall": 0.0,
            "precision": 0.0,
            "f1": 0.0,
            "maximum_matching_ratio": 0.0,
        }

    scores = [[overlap_score(m, c) for c in catalogue] for m in modules]
    matched_complex = [
        any(scores[i][j] >= match_threshold for i in range(len(modules))) for j in range(len(catalogue))
    ]
    matched_module = [
        any(scores[i][j] >= match_threshold for j in range(len(catalogue))) for i in range(len(modules))
    ]
    recall = sum(matched_complex) / len(catalogue)
    precision = sum(matched_module) / len(modules)
    f1 = 0.0 if recall + precision == 0 else 2 * recall * precision / (recall + precision)

    cost = [[-scores[i][j] for j in range(len(catalogue))] for i in range(len(modules))]
    row_idx, col_idx = linear_sum_assignment(cost)
    mmr = sum(scores[i][j] for i, j in zip(row_idx, col_idx)) / len(catalogue)

    return {
        "modules": len(modules),
        "complexes": len(catalogue),
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "maximum_matching_ratio": mmr,
    }


__all__ = [
    "CORUM_MEMBER_COLUMNS",
    "DEFAULT_CONFIDENCE_CUTOFF",
    "SyntheticComplexInstance",
    "evaluate_recovery",
    "generate_synthetic_ppi_network",
    "jaccard_similarity",
    "load_complex_catalogue",
    "load_string_links",
    "overlap_score",
    "reduce_complexes",
    "score_modules_against_catalogue",
    "threshold_by_confidence",
]
