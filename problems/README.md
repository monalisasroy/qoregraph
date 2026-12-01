# Problem instances: the accepted input forms

This directory holds the committed instances, and this file states the exact form of every input the loader accepts, so a reader can supply a graph of their own and run it through the pipeline. Every field is validated at the boundary (`src/qoregraph/problems/instances.py` and `loaders.py`): a malformed file is rejected with the offending property named.

## The instance file (TOML)

Every instance is one TOML file in this directory (or any directory named with `--problems-dir`). The graph itself comes from either a generator or a file, exactly one of the two.

    name = "my_instance"       # optional; defaults to the filename stem, and is
                               # rejected when given and different from it
    problem = "maxis"          # required; one of maxis | mwis | minvc | maxcl | mwcl | maxcut
    generator = "erdos_renyi"  # either this (erdos_renyi | random_regular) ...
    file = "problems/graph1.npy"  # ... or this: a path to a .gph or .npy graph file
    n = 40                     # generator instances: vertex count
    p = 0.15                   # erdos_renyi: edge probability
    d = 3                      # random_regular: degree
    seed = 1                   # generator seed (default 1)
    weight_seed = 7            # optional: seeded random node weights for weighted problems
    weights = "problems/w.txt" # optional: node weights read from a text file, one weight
                               # per line in vertex order 0 .. n-1, for instances whose
                               # weights are data rather than synthetic. The count must
                               # equal the vertex count and every value must be a finite
                               # positive number. Rejected together with weight_seed,
                               # which would silently overwrite it.
    reformulation = "profit-cover-weighted"
                               # optional: a QUBO route to compare against. Every problem
                               # already declares the route it uses, so this field exists
                               # for running a comparison, never for getting an answer. A
                               # route the named problem does not declare is rejected, and
                               # so is any route at all on maxcut, which has no
                               # reformulation layer. Routes: penalty; profit-cover, the
                               # unweighted Maximum Profit Cover, offered only where every
                               # weight is 1; profit-cover-weighted, the same twin carried
                               # to node weights.
    solver = "highs"           # optional: any backend valid for the named problem, from
                               # the registry in src/qoregraph/problems/classes.py
    output = "results"         # optional: the directory the run writes its log and figures to

An unrecognised field, an unknown value, a backend invalid for the named problem, or a declared `name` that does not equal the file stem is an error naming the allowed set. The name has to match because the output tag is derived from it, so a name disagreeing with its file writes results under a heading the caller did not ask for.

## A graph of your own: the .npy form

A dense adjacency (or weighted adjacency) matrix saved with `numpy.save`:

- a square, 2-dimensional array;
- symmetric (`W[i, j] == W[j, i]`);
- zero diagonal (no self-loops);
- non-negative entries.

Vertices are the row indices `0 .. n-1`. A nonzero entry `W[i, j]` becomes the edge `(i, j)` with weight `W[i, j]`. To run one:

    import numpy as np
    np.save("problems/graph1.npy", W)

then write a TOML beside it with `file = "problems/graph1.npy"` and the problem name, and run

    python3 run.py run --instance my_instance

## The .gph form (DIMACS)

The DIMACS edge-list format: a `p edge <n> <m>` header line, then one `e <u> <v>` line per edge, vertices numbered from 1. The committed QOBLIB instances under this directory use this form; their provenance and checksums are stated in `docs/notes.md`. The CATS winner-determination conflict graphs under `wdp/` use the same form; their generation parameters, conversion rule, and verified values are stated in `wdp/PROVENANCE.md`.

## `iea37/`

The IEA Wind Task 37 case-study sites (16-, 36-, and 64-turbine boundaries, radii 1300, 2000, and 3000 m) as WFLO-MWIS instances of 317, 749, and 1669 candidate positions, weighted by expected annual power under the Task 37 wind rose and wake model; `iea37/PROVENANCE.md` has the sources, the modelling choices, and the certified optima.
