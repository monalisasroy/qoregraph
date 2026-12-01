# Provenance: real QOBLIB instances

These 15 files are Maximum Independent Set instances from QOBLIB (the
Quantum Optimization Benchmark Library, Koch et al., arXiv:2504.03832,
2025), fetched from the official GitHub mirror,
[ZIB-AOPT/QOBLIB](https://github.com/ZIB-AOPT/QOBLIB), section
`07-independentset`. QOBLIB's data is licensed CC BY 4.0
(`LICENSE.data` in that repository); these files are redistributed here
under that licence, with attribution.

Each `.gph` file is the DIMACS ascii graph format `loaders.py` already
reads, unmodified from the upstream repository. Vertices are 1-indexed
in the file and 0-indexed once loaded, per `loaders.py`'s own
convention.

## Instances and their recorded best-known independent-set size

| Instance | Vertices | Edges | Best known MIS | Original source |
|---|---|---|---|---|
| `sloane_1dc_64` | 64 | 543 | 10 | OEIS A265032 |
| `es60fst02` | 186 | 280 | 88 | SteinLib ES60FST |
| `aves-sparrow-social` | 52 | 454 | 13 | Network Data Repository |
| `karate` | 34 | 78 | 20 | Network Data Repository |
| `chesapeake` | 39 | 170 | 17 | Network Data Repository |
| `C125-9` | 125 | 787 | 34 | Network Data Repository (DIMACS second challenge, originally a maximum-clique instance, already complemented) |
| `es60fst01` | 123 | 159 | 60 | SteinLib ES60FST |
| `es60fst03` | 113 | 142 | 55 | SteinLib ES60FST |
| `es60fst04` | 162 | 238 | 78 | SteinLib ES60FST |
| `farm` | 17 | 39 | 10 | Network Data Repository |
| `football` | 35 | 118 | 16 | Network Data Repository |
| `insecta-ant-colony1-day38` | 56 | 1134 | 6 | Network Data Repository |
| `mammalia-kangaroo-interactions` | 17 | 91 | 4 | Network Data Repository |
| `sloane_1dc_128` | 128 | 1471 | 16 | OEIS A265032 |
| `sloane_1zc_128` | 128 | 1120 | 18 | OEIS A265032 |

`sloane_1dc_64` and `es60fst02` are the first validation pair.
`aves-sparrow-social` is the Egger et al. QOBLIB submission used as the
first anchor to reproduce (52 variables, penalty QUBO, depth-1 QAOA,
greedy post-processing, best objective 13).

The 9 instances below the first 6 (`es60fst01`, `es60fst03`,
`es60fst04`, `farm`, `football`, `insecta-ant-colony1-day38`,
`mammalia-kangaroo-interactions`, `sloane_1dc_128`, `sloane_1zc_128`)
were added specifically to compare directly against Angara et al.
(arXiv:2604.25162, already cited as `2026_angara_workflows` in
`references.bib`), whose own Table I reports these exact instances by
these exact names. Every recorded best-known value above was read from
QOBLIB's own `07-independentset/solutions/*.opt.sol` files (a sparse
git checkout of the mirror, not the GitHub API), then
cross-checked against the paper's own "Opt" column before being
committed here: all 9 agree exactly. `docs/notes.md` carries the full
instance-by-instance comparison against that paper's reported pipeline.

`tests/test_qoblib_instances.py` checks the pipeline against every value
in this table directly, not only against the exact bitmask engine.

## What is not here

The DIMACS second-challenge and BHOSLIB families beyond `C125-9` (the
`brock`, `frb`, `hamming`, `keller`, `p_hat`, and similar instances) are
also present in the QOBLIB mirror and are licensed the same way, but are
not committed here: several (`brock200-1` at 200 vertices and 14834
edges, `frb45-21-3` at 945 vertices and 58245 edges) are dense enough
that an exact HiGHS solve is not a quick CI step, and this selection is
sized to run in seconds, matching the synthetic instances beside it.
Bringing in a harder tier is a small, mechanical follow-up (copy the
`.gph` file from the same mirror, add a TOML instance pointing at it),
not a rebuild.

Angara et al.'s Table II also reports results on `bio-celegans`,
`bio-diseasome`, `bio-yeast`, `ca-netscience`, `ia-email-univ`,
`ia-enron-only`, `ia-fb-messages`, `ia-infect-dublin`,
`ia-infect-hyper`, `inf-power`, and `rt-retweet`, sourced directly from
the Network Data Repository rather than through the QOBLIB mirror.
These graphs are not
included, because no licensed mirror of them was found.
