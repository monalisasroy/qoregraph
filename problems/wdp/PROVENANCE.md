# Provenance: CATS winner-determination conflict graphs

These 9 files are Maximum Independent Set instances derived from the
Combinatorial Auction Test Suite (CATS), the standard benchmark
generator for the winner determination problem (Leyton-Brown, Pearson,
and Shoham, "Towards a Universal Test Suite for Combinatorial Auction
Algorithms", ACM Conference on Electronic Commerce, EC-00, 2000). The
winner determination problem is weighted set packing, the same
mathematical structure as the cycle-conflict formulation of railway
rolling stock planning (Guth Jarkovsky et al., arXiv:2606.11383): each
bid is a set of goods, two bids conflict when they share a good, and
every good induces a clique over the bids containing it, so the
conflict graph is a union of cliques with one clique per good, the
few-constraints-many-columns shape whose independent sets are the
feasible allocations.

## Generation

Instances were generated locally with CATS v2.2, built from the
official GitHub repository
[kevinlb1/CATS](https://github.com/kevinlb1/CATS) at commit
`38cbf35f5c36796522cb76895fd6388f0dd63f5c` (2019-07-13), CPLEX and
lp_solve feature calculation disabled. The repository carries no
licence file; the files here are outputs of the generator run for this
project, not files copied from the upstream repository, and the suite
is published for exactly this benchmarking use. All runs used seed
20260802 and the distribution defaults. The three distributions were
chosen for their structural kinship with timetable conflict graphs:
`scheduling` (job scheduling with deadlines, temporal overlap),
`matching` (airport slot matching, temporal assignment), and `paths`
(bids are paths in a transportation network, spatial overlap).

| Instance | Distribution | Goods requested | Bids in file |
|---|---|---|---|
| `cats_sched_s` | scheduling | 24 | 77 |
| `cats_sched_m` | scheduling | 40 | 173 |
| `cats_sched_l` | scheduling | 60 | 449 |
| `cats_match_s` | matching | 16 | 73 |
| `cats_match_m` | matching | 24 | 162 |
| `cats_match_l` | matching | 36 | 424 |
| `cats_paths_s` | paths | 25 | 74 |
| `cats_paths_m` | paths | 49 | 163 |
| `cats_paths_l` | paths | 81 | 420 |

## Conversion rule

One vertex per bid, in file order. Two bids are joined by an edge when
their good sets intersect, dummy goods included: CATS emits one dummy
good per multi-bid bidder to encode an exclusive-or between that
bidder's bids, so sharing a dummy good is a conflict by construction.
The `.gph` files are the DIMACS ascii form `loaders.py` already reads,
1-indexed in the file and 0-indexed once loaded. Each instance also
carries a `.weights.txt` sidecar with one bid price per line in vertex
order, read by the loader's `weights` field. Every instance is
committed twice: as unweighted `maxis` (`cats_<name>.toml`, the
maximum number of mutually compatible bids) and as `mwis` under the
bid prices (`cats_<name>_mwis.toml`, winner determination proper).

## Verified values

Every value below was computed in the session that committed these
files, by 2 independent exact routes at different levels: the
graph-side HiGHS backend through the qoregraph loader, and a set-packing
MILP with one constraint per good built directly from the CATS bid
files, never touching the conflict graph. The 6 instances with at most
200 vertices were additionally confirmed by a third route, NetworkX
maximum clique on the complement graph. All routes agree on all
instances they reached.

| Instance | Vertices | Edges | Density | MIS |
|---|---|---|---|---|
| `cats_sched_s` | 77 | 1846 | 0.631 | 4 |
| `cats_sched_m` | 173 | 5997 | 0.403 | 5 |
| `cats_sched_l` | 449 | 28706 | 0.285 | 9 |
| `cats_match_s` | 73 | 901 | 0.343 | 6 |
| `cats_match_m` | 162 | 2944 | 0.226 | 8 |
| `cats_match_l` | 424 | 14502 | 0.162 | 11 |
| `cats_paths_s` | 74 | 695 | 0.257 | 15 |
| `cats_paths_m` | 163 | 2251 | 0.170 | 29 |
| `cats_paths_l` | 420 | 16066 | 0.183 | 42 |

The weighted optima under the bid prices were verified by the same
2-route discipline, the graph-side HiGHS MWIS through the loader
against the weighted set-packing MILP on the bid files, agreeing to
within 1e-6 on all 9:

| Instance | MWIS optimum |
|---|---|
| `cats_sched_s_mwis` | 41.5083 |
| `cats_sched_m_mwis` | 41.1159 |
| `cats_sched_l_mwis` | 87.2946 |
| `cats_match_s_mwis` | 47.1761 |
| `cats_match_m_mwis` | 75.4328 |
| `cats_match_l_mwis` | 98.7021 |
| `cats_paths_s_mwis` | 9.4612 |
| `cats_paths_m_mwis` | 18.1386 |
| `cats_paths_l_mwis` | 30.0052 |

A pipeline run on `cats_match_s` returned value 6 with reduction
fraction 0.0000: the union-of-cliques structure carries no pendant or
degree-2 vertices, so the current kernelisation rules do not fire on
this family, consistent with the density dependence of reduction
recorded in the master document. A dominance rule (remove bid i when
some bid j has a neighbourhood contained in bid i's and a weight at
least as large) is the reduction this family invites, and is recorded
as future work, not implemented here.

## What is not here

No file from the upstream CATS repository is redistributed. The RAIL
railway crew scheduling instances (OR-Library, Caprara, Fischetti, and
Toth) and the 2026 Netherlands Railways crew benchmark
(arXiv:2606.10081) were surveyed for this family and are set covering
rather than set packing; they are usable through an iterative
pack-and-remove outer loop, and their hosts sit outside this
environment's allowed download domains, so they are cited in
`docs/notes.md` rather than committed.
