# Changelog

Each release lists what changed for a user of the package. Versions follow semantic versioning; while the major version is 0, a minor version may change behaviour.

## 0.8.0, 30 November 2026

### Added

- Six proved reduction rules for the independent-set family: domination, neighbourhood dominance, degree-2 fold, degree-2 triangle inclusion, the Nemhauser-Trotter LP rule, and the high-degree rule. Neighbourhood dominance removes a vertex whose closed neighbourhood contains that of an adjacent vertex at least as heavy; its proof is in the docstring of `reduction/reduce.py`. On the Mosetti wind-farm ladder (10 to 320 sites, uniform and weighted) the six rules leave an empty kernel; on the IEA37 sites they remove 13.9, 11.7, and 5.8 percent of the 317, 749, and 1669 candidates.
- Commands with plain names: `reduce`, `solve-direct`, `run`, `benchmark`, `compare`, `circuit-cost`, `check`, and the study commands; flags `--simulator numpy|aer`, `--split rules|communities`, and `--pipeline NAME`.
- Result and registry fields with plain names: `goal` (`maximise` or `minimise`), `n_before_reduction`, `n_after_reduction`, `fraction_removed`, `was_reduced`, `pipeline`, `solved_as`, `uses_complement_graph`, `answer_from_independent_set`, `can_reduce`, `why_no_reduction`, `formulations`, and `default_formulation`.
- `reduce` prints one sentence per instance, for example `qoblib_es60fst02: 186 sites, 27 left after reduction (85.5% removed)`.
- Instance paths in a TOML file are read from the repository root when they do not exist from the working directory; an unknown instance name ends in a one-line message; an unknown flag is refused by name.
- The Max-Cut log names the solver that ran: past the exact-engine cap of 22 vertices, `--solver highs` runs local search, and the row says `local-search`.
- Tests that check the reduction rules and every problem class against exhaustive enumeration on small instances.
- Two solvers on the menu: `brute-force`, exhaustive search over every set of sites (up to 22), for every problem type; and `qaoa-warm`, QAOA started from the LP relaxation of the independent-set problem.
- `docs/windfarm.md`: the wake models, the spacing rule, the mapping of a layout to an independent set, the approximation it rests on, and the committed sites, with references.
- A walkthrough notebook on a wind-farm site: reduction, every solver on the menu on one farm, and an IEA37 site.
- Checks before every commit with pre-commit (`.pre-commit-config.yaml`): YAML and TOML validity, merge markers, private keys, file size, line endings, and ruff.
