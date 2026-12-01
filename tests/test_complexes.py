"""Cross-checks for protein-complex detection.

The central question this file answers empirically, not by assumption:
does thresholding a synthetic confidence-weighted network and running
the existing unweighted MAXCL path recover a planted complex?
An exploratory check (5 seeds, default parameters, and again with
background confidence overlapping the cutoff) found the largest
planted complex recovered exactly (Jaccard 1.0) in every case; that
sweep is reproduced here as the permanent test.
"""

from __future__ import annotations

import networkx as nx
import pytest

from qoregraph.tools.complexes import (
    CORUM_MEMBER_COLUMNS,
    DEFAULT_CONFIDENCE_CUTOFF,
    evaluate_recovery,
    generate_synthetic_ppi_network,
    jaccard_similarity,
    load_complex_catalogue,
    load_string_links,
    overlap_score,
    reduce_complexes,
    score_modules_against_catalogue,
    threshold_by_confidence,
)


# --- generate_synthetic_ppi_network -----------------------------------------


def test_complexes_are_disjoint_and_cover_only_their_own_vertices():
    instance = generate_synthetic_ppi_network(n_complexes=4, seed=1)
    seen: set = set()
    for complex_ in instance.complexes:
        assert not (seen & complex_), "planted complexes overlap"
        seen |= complex_


def test_complex_internal_edges_are_complete_and_high_confidence():
    instance = generate_synthetic_ppi_network(
        n_complexes=3, complex_confidence_range=(0.8, 0.95), seed=2
    )
    for complex_ in instance.complexes:
        members = list(complex_)
        for i, u in enumerate(members):
            for v in members[i + 1 :]:
                assert instance.graph.has_edge(u, v), f"{u}-{v} missing inside a planted complex"
                confidence = instance.graph.edges[u, v]["confidence"]
                assert 0.8 <= confidence <= 0.95


def test_background_vertices_are_present_and_sparser():
    instance = generate_synthetic_ppi_network(
        n_complexes=2, complex_size_range=(4, 4), background_n=20, background_density=0.05, seed=3
    )
    n_complex_vertices = sum(len(c) for c in instance.complexes)
    assert instance.graph.number_of_nodes() == n_complex_vertices + 20


def test_reproducible_under_fixed_seed():
    a = generate_synthetic_ppi_network(seed=7)
    b = generate_synthetic_ppi_network(seed=7)
    assert a.complexes == b.complexes
    assert set(a.graph.edges) == set(b.graph.edges)


def test_rejects_bad_parameters():
    with pytest.raises(ValueError):
        generate_synthetic_ppi_network(n_complexes=0)
    with pytest.raises(ValueError):
        generate_synthetic_ppi_network(complex_size_range=(1, 3))  # low must be >= 2
    with pytest.raises(ValueError):
        generate_synthetic_ppi_network(complex_size_range=(6, 3))  # high < low
    with pytest.raises(ValueError):
        generate_synthetic_ppi_network(background_density=1.5)


# --- threshold_by_confidence --------------------------------------------


def test_threshold_keeps_only_edges_at_or_above_cutoff():
    g = nx.Graph()
    g.add_edge(0, 1, confidence=0.9)
    g.add_edge(1, 2, confidence=0.5)
    g.add_edge(2, 3, confidence=0.7)
    result = threshold_by_confidence(g, cutoff=0.7)
    assert set(result.edges) == {(0, 1), (2, 3)}


def test_threshold_keeps_every_vertex_even_if_isolated():
    g = nx.Graph()
    g.add_edge(0, 1, confidence=0.1)
    g.add_node(2)
    result = threshold_by_confidence(g, cutoff=0.5)
    assert set(result.nodes) == {0, 1, 2}
    assert result.number_of_edges() == 0


def test_threshold_rejects_bad_cutoff():
    g = nx.path_graph(3)
    with pytest.raises(ValueError):
        threshold_by_confidence(g, cutoff=-0.1)
    with pytest.raises(ValueError):
        threshold_by_confidence(g, cutoff=1.1)


# --- jaccard_similarity ---------------------------------------------------


def test_jaccard_identical_sets_is_one():
    assert jaccard_similarity({1, 2, 3}, {1, 2, 3}) == 1.0


def test_jaccard_disjoint_sets_is_zero():
    assert jaccard_similarity({1, 2}, {3, 4}) == 0.0


def test_jaccard_partial_overlap():
    assert jaccard_similarity({1, 2, 3}, {2, 3, 4}) == pytest.approx(2 / 4)


def test_jaccard_both_empty_is_one():
    assert jaccard_similarity(set(), set()) == 1.0


# --- the actual recovery validation, empirical -----------------------------


@pytest.mark.parametrize("seed", range(8))
def test_largest_planted_complex_is_recovered_exactly(seed):
    """Planted complex sizes are drawn independently, so 2 complexes can
    legitimately tie for largest (seeds 6 and 7 below both do, 2
    complexes of size 8 each); a first version of this test compared
    against Python's `max(complexes, key=len)`, which breaks such a tie
    arbitrarily and does not necessarily agree with which same-size
    complex MAXCL's own solver happens to return, and failed on exactly
    those 2 seeds even though recovery was perfect. The claim
    that holds, checked here: the recovered clique matches
    some planted complex exactly (Jaccard 1.0), and that complex's size
    equals the largest planted size, which is well defined even under a
    tie in a way that "the" largest complex, as a specific object, is
    not."""
    instance = generate_synthetic_ppi_network(n_complexes=4, seed=seed)
    result = reduce_complexes(instance.graph, cutoff=DEFAULT_CONFIDENCE_CUTOFF)
    recovery = evaluate_recovery(result.solution, instance.complexes)
    largest_planted_size = max(len(c) for c in instance.complexes)
    assert recovery["jaccard"] == pytest.approx(1.0)
    assert len(recovery["best_match"]) == largest_planted_size


@pytest.mark.parametrize("seed", range(5))
def test_recovery_holds_even_with_overlapping_confidence_ranges(seed):
    """The harder case: background noise confidence can exceed the
    cutoff (up to 0.85 against a 0.7 cutoff), so some noise edges do
    survive thresholding; recovery still holds because sparse survived
    noise is very unlikely to form a clique as large as a planted
    complex's guaranteed complete internal structure."""
    instance = generate_synthetic_ppi_network(
        n_complexes=4, background_confidence_range=(0.05, 0.85), background_density=0.08, seed=seed
    )
    result = reduce_complexes(instance.graph, cutoff=0.7)
    recovery = evaluate_recovery(result.solution, instance.complexes)
    assert recovery["jaccard"] == pytest.approx(1.0)


def test_detected_complex_is_a_genuine_clique_in_the_original_network():
    """The detected vertex set is checked as a clique against the
    ORIGINAL (unthresholded) network too, not only the thresholded one,
    since every edge that survives thresholding is, by construction, an
    edge of the original network as well."""
    from qoregraph.graphs import is_clique

    instance = generate_synthetic_ppi_network(n_complexes=3, seed=4)
    result = reduce_complexes(instance.graph, cutoff=0.7)
    assert is_clique(instance.graph, result.solution)


def test_evaluate_recovery_with_no_ground_truth():
    result = evaluate_recovery({1, 2, 3}, [])
    assert result["best_match"] is None
    assert result["jaccard"] == 0.0


def test_reduce_complexes_with_greedy_solver_still_finds_a_clique():
    from qoregraph.graphs import is_clique

    instance = generate_synthetic_ppi_network(n_complexes=3, seed=5)
    result = reduce_complexes(instance.graph, cutoff=0.7, solver="greedy")
    assert is_clique(instance.graph, result.solution)
    assert len(result.solution) > 0


# --- load_string_links, against a hand-written fixture file -----------------


def _write(tmp_path, name, content):
    path = tmp_path / name
    path.write_text(content)
    return path


def test_load_string_links_parses_a_small_fixture(tmp_path):
    content = (
        "protein1 protein2 combined_score\n"
        "P1 P2 900\n"
        "P2 P3 400\n"
        "P1 P3 750\n"
    )
    path = _write(tmp_path, "links.txt", content)
    graph, labels = load_string_links(path, threshold=700)
    assert graph.number_of_edges() == 2  # the 400-score edge is filtered out
    assert set(labels.values()) == {"P1", "P2", "P3"}
    # P1-P2 (900) and P1-P3 (750) survive threshold 700; P2-P3 (400) does not
    edge_names = {frozenset((labels[u], labels[v])) for u, v in graph.edges}
    assert edge_names == {frozenset(("P1", "P2")), frozenset(("P1", "P3"))}


def test_load_string_links_header_is_skipped():
    pass  # covered directly above: the header's last field, "combined_score", is not an integer


def test_load_string_links_excludes_self_loops(tmp_path):
    content = "protein1 protein2 combined_score\nP1 P1 999\nP1 P2 999\n"
    path = _write(tmp_path, "selfloop.txt", content)
    graph, labels = load_string_links(path, threshold=0)
    assert graph.number_of_edges() == 1


def test_load_string_links_applies_weight_map(tmp_path):
    content = "protein1 protein2 combined_score\nP1 P2 900\n"
    path = _write(tmp_path, "weighted.txt", content)
    graph, labels = load_string_links(path, threshold=700, weight_map={"P1": 5.0, "P2": 3.0})
    name_to_id = {name: i for i, name in labels.items()}
    from qoregraph.graphs import node_weight

    assert node_weight(graph, name_to_id["P1"]) == 5.0
    assert node_weight(graph, name_to_id["P2"]) == 3.0


def test_load_string_links_defaults_weight_to_one(tmp_path):
    content = "protein1 protein2 combined_score\nP1 P2 900\n"
    path = _write(tmp_path, "unweighted.txt", content)
    graph, labels = load_string_links(path, threshold=700)
    from qoregraph.graphs import node_weight

    assert all(node_weight(graph, v) == 1.0 for v in graph.nodes)


def test_load_string_links_rejects_negative_threshold(tmp_path):
    path = _write(tmp_path, "x.txt", "protein1 protein2 combined_score\nP1 P2 900\n")
    with pytest.raises(ValueError):
        load_string_links(path, threshold=-1)


def test_load_string_links_rejects_empty_data(tmp_path):
    path = _write(tmp_path, "empty.txt", "protein1 protein2 combined_score\n")
    with pytest.raises(ValueError):
        load_string_links(path, threshold=0)


# --- load_complex_catalogue, against hand-written fixtures -------------------


def test_load_complex_catalogue_with_default_column_name(tmp_path):
    content = (
        "ComplexName\tsubunits(UniProt IDs)\tOrganism\n"
        "Complex A\tP1;P2;P3\tHuman\n"
        "Complex B\tP4;P5\tHuman\n"
    )
    path = _write(tmp_path, "corum.tsv", content)
    catalogue = load_complex_catalogue(path)
    assert {frozenset(c) for c in catalogue} == {frozenset({"P1", "P2", "P3"}), frozenset({"P4", "P5"})}


@pytest.mark.parametrize("column_name", list(CORUM_MEMBER_COLUMNS))
def test_load_complex_catalogue_tries_every_known_column_spelling(tmp_path, column_name):
    content = f"ComplexName\t{column_name}\n" f"Complex A\tP1;P2\n"
    path = _write(tmp_path, "variant.tsv", content)
    catalogue = load_complex_catalogue(path)
    assert catalogue == [{"P1", "P2"}]


def test_load_complex_catalogue_custom_members_column(tmp_path):
    content = "Name\tMembers\nA\tP1;P2;P3\n"
    path = _write(tmp_path, "custom.tsv", content)
    catalogue = load_complex_catalogue(path, members_column="Members")
    assert catalogue == [{"P1", "P2", "P3"}]


def test_load_complex_catalogue_custom_delimiter_and_separator(tmp_path):
    content = "Name,subunits(UniProt IDs)\nA,P1|P2\n"
    path = _write(tmp_path, "csv.txt", content)
    catalogue = load_complex_catalogue(path, delimiter=",", id_separator="|")
    assert catalogue == [{"P1", "P2"}]


def test_load_complex_catalogue_organism_filter(tmp_path):
    content = (
        "ComplexName\tsubunits(UniProt IDs)\tOrganism\n"
        "Complex A\tP1;P2\tHuman\n"
        "Complex B\tP3;P4\tMouse\n"
    )
    path = _write(tmp_path, "organism.tsv", content)
    catalogue = load_complex_catalogue(path, organism="Human")
    assert catalogue == [{"P1", "P2"}]


def test_load_complex_catalogue_drops_single_member_complexes(tmp_path):
    content = "ComplexName\tsubunits(UniProt IDs)\nA\tP1\nB\tP2;P3\n"
    path = _write(tmp_path, "singles.tsv", content)
    catalogue = load_complex_catalogue(path)
    assert catalogue == [{"P2", "P3"}]


def test_load_complex_catalogue_rejects_empty_file(tmp_path):
    path = _write(tmp_path, "empty.tsv", "")
    with pytest.raises(ValueError):
        load_complex_catalogue(path)


def test_load_complex_catalogue_rejects_unknown_column(tmp_path):
    content = "Name\tWeirdColumn\nA\tP1;P2\n"
    path = _write(tmp_path, "unknown.tsv", content)
    with pytest.raises(ValueError):
        load_complex_catalogue(path)


# --- score_modules_against_catalogue -----------------------------------------


def test_overlap_score_hand_computed():
    assert overlap_score({1, 2, 3}, {1, 2, 3}) == pytest.approx(1.0)
    assert overlap_score({1, 2}, {3, 4}) == 0.0
    # intersection {2,3} size 2, |a|=3, |b|=3: 2^2 / (3*3) = 4/9
    assert overlap_score({1, 2, 3}, {2, 3, 4}) == pytest.approx(4 / 9)


def test_score_perfect_recovery():
    modules = [{1, 2, 3}, {4, 5, 6}]
    catalogue = [{1, 2, 3}, {4, 5, 6}]
    result = score_modules_against_catalogue(modules, catalogue)
    assert result["recall"] == pytest.approx(1.0)
    assert result["precision"] == pytest.approx(1.0)
    assert result["f1"] == pytest.approx(1.0)
    assert result["maximum_matching_ratio"] == pytest.approx(1.0)


def test_score_no_overlap_at_all():
    modules = [{1, 2, 3}]
    catalogue = [{7, 8, 9}]
    result = score_modules_against_catalogue(modules, catalogue)
    assert result["recall"] == 0.0
    assert result["precision"] == 0.0
    assert result["maximum_matching_ratio"] == 0.0


def test_score_empty_modules_or_catalogue():
    assert score_modules_against_catalogue([], [{1, 2}])["recall"] == 0.0
    assert score_modules_against_catalogue([{1, 2}], [])["precision"] == 0.0


@pytest.mark.parametrize("seed", range(20))
def test_maximum_matching_ratio_matches_brute_force(seed):
    """The Hungarian-algorithm route (scipy.optimize.linear_sum_assignment)
    cross-checked against a brute-force search over every permutation for
    small module/catalogue counts, an independent computation of the
    same quantity."""
    import itertools
    import random as _random

    rng = _random.Random(seed)
    n = rng.randint(2, 4)
    universe = list(range(10))
    modules = [set(rng.sample(universe, rng.randint(2, 5))) for _ in range(n)]
    catalogue = [set(rng.sample(universe, rng.randint(2, 5))) for _ in range(n)]

    result = score_modules_against_catalogue(modules, catalogue, match_threshold=2.0)  # threshold irrelevant to mmr
    scores = [[overlap_score(m, c) for c in catalogue] for m in modules]

    best_brute = 0.0
    for perm in itertools.permutations(range(n)):
        total = sum(scores[i][perm[i]] for i in range(n))
        best_brute = max(best_brute, total)
    expected_mmr = best_brute / len(catalogue)
    assert result["maximum_matching_ratio"] == pytest.approx(expected_mmr)


# --- end-to-end: real-format loaders feeding the existing recovery path -----


def test_string_and_corum_fixtures_feed_the_existing_maxcl_path(tmp_path):
    """The point of building these loaders: a real (here, hand-written
    but format-correct) STRING file and CORUM file should flow through
    exactly the same reduce_complexes and score_modules_against_catalogue
    calls the synthetic generator's output does, with no special-casing.
    """
    from qoregraph.graphs import is_clique

    links = (
        "protein1 protein2 combined_score\n"
        "P1 P2 900\nP1 P3 900\nP2 P3 900\n"  # a triangle, every edge at high confidence
        "P1 P4 100\n"  # 1 low-confidence noise edge
    )
    links_path = _write(tmp_path, "links.txt", links)
    catalogue_content = "ComplexName\tsubunits(UniProt IDs)\nC1\tP1;P2;P3\n"
    catalogue_path = _write(tmp_path, "corum.tsv", catalogue_content)

    graph, labels = load_string_links(links_path, threshold=700)
    catalogue = load_complex_catalogue(catalogue_path)

    result = reduce_complexes(graph, cutoff=700 / 1000)  # thresholds are already applied by load_string_links
    assert is_clique(graph, result.solution)
    detected_names = {labels[v] for v in result.solution}

    score = score_modules_against_catalogue([detected_names], catalogue)
    assert score["recall"] == pytest.approx(1.0)
