"""The problem-class registry: one declarative record per problem this
package solves, and the single source of truth every other module reads.

This module lives in qoregraph.problems, the code subpackage that mirrors
the repository's problems/ data directory: the records that define what
a problem is (here, classes.py) and the loader that reads a committed
instance of one (instances.py) sit under the one name a reader already
associates with problems, instead of inside a grab-bag core package
with 2 nearly identical module names.

Before this module existed, what the package knew about a problem was
scattered as membership tuples across 4 files: the loader's allowed
names, the pipeline's family, complement-graph and goal tuples, the
checker's if-chain, and the compare command's default backend sets. A
fact stated in 4 places drifts; the stale loader validation this module
replaced (an instance file could name only 2 of the 6 backends the CLI
itself accepted) was found by exactly that drift. Here each problem is
one frozen record, and pipeline routing, instance validation, solution
checking, CLI defaults, and the printed reason a stage does not apply
all read the record.

Attributes carry data only, never callables, so this module sits at the
bottom of the import graph (it imports nothing from qoregraph) and every
layer above it can read the registry without a cycle. The backend name
tuples below are therefore literals, deliberately restated from
qoregraph.solvers.dispatch rather than imported from it, and
tests/test_problem_classes.py pins the two statements equal, so the
duplication cannot drift silently; that test failing is the signal a
backend was added in one place and not the other.

Every attribute is consumed somewhere, named here so an unused field
cannot sit in the record looking load-bearing: name, goal, and solved_as
route pipeline.solve; uses_complement_graph selects the working graph;
answer_from_independent_set interprets the independent set found (MINVC reads the vertex
complement of the independent set, everything else reads it directly);
can_reduce and why_no_reduction drive the reduce stage and the message the
reduce command prints where the stage does not apply; solvers validates
an instance's own named backend at the loader boundary and the CLI's
overrides; default_solvers is the compare command's unattended
backend set (every backend a plain install provides); formulations
is the set of QUBO routes valid for this problem and default_formulation is
the 1 the pipeline uses unless a caller overrides it, so a user names a
route only to run a comparison, never to get an answer.

Pre- and post-processing are attributes here, not a class hierarchy,
because the package carries exactly one pre-processor (the 6-rule
kernelisation) and one post-processor (repair), and an abstraction over
a set of size 1 is surface without return; the day a second concrete
pre-processing method lands (struction rules, a Max-Cut contraction
pass), these attributes are the seam it slots into.

A 3rd engine, "coverage" (problem name "maxcover", qoregraph.coverage),
joined this way rather than through a new abstraction, the same
reasoning: ProblemClass already tolerates an engine with no complement
and no reformulation layer (maxcut proved that shape), and coverage
needs nothing more, only its own why_no_reduction (no reduce stage,
qoregraph.coverage's own docstring states why) and its own backend tuple.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# The DCQO solver is optional. The flag is read from the presence of its
# two module files, so that this module still imports nothing from
# qoregraph, and every backend tuple below lists dcqo only where it can run.
_PACKAGE = Path(__file__).resolve().parent.parent
DCQO_AVAILABLE = (_PACKAGE / "quantum" / "dcqo.py").is_file() and (_PACKAGE / "solvers" / "dcqo_solver.py").is_file()


def _with_dcqo(names: tuple) -> tuple:
    return names if DCQO_AVAILABLE else tuple(n for n in names if n != "dcqo")


# Backend capability by engine. Literals on purpose; see the module
# docstring for why these restate qoregraph.solvers.dispatch, and
# tests/test_problem_classes.py for the pin that keeps them equal.
INDEPENDENT_SET_BACKENDS = _with_dcqo(("brute-force", "greedy", "greedy-weight", "highs", "dwave-tabu", "openjij-sa", "openjij-sqa", "pi-gnn", "qaoa", "qaoa-warm", "qaoa-layerwise", "dcqo", "adapt-qaoa", "qaoa-mps", "paulicorr"))
MAXCUT_BACKENDS = _with_dcqo(("brute-force", "local-search", "highs", "vector-program", "dwave-tabu", "openjij-sa", "openjij-sqa", "pi-gnn", "qaoa", "qaoa-layerwise", "dcqo", "adapt-qaoa", "qaoa-mps", "paulicorr"))
COVERAGE_BACKENDS = _with_dcqo(("brute-force", "highs", "dwave-tabu", "openjij-sa", "openjij-sqa", "qaoa", "qaoa-layerwise", "dcqo", "adapt-qaoa", "qaoa-mps", "paulicorr"))
INDEPENDENT_SET_SWEEP_DEFAULTS = ("greedy", "greedy-weight", "highs", "dwave-tabu", "openjij-sa", "openjij-sqa", "paulicorr")
MAXCUT_SWEEP_DEFAULTS = ("local-search", "vector-program", "dwave-tabu", "openjij-sa", "openjij-sqa", "paulicorr")
COVERAGE_SWEEP_DEFAULTS = ("highs", "dwave-tabu", "openjij-sa", "openjij-sqa", "paulicorr")

# QUBO routes by problem. Literals for the same reason the backend
# tuples above are literals, and pinned against
# qoregraph.reduction.reformulate.ROUTES by tests/test_problem_classes.py.
# profit-cover is the published unweighted Maximum Profit Cover, whose
# vertex term counts vertices rather than weight, so it is offered only
# where every weight is 1; profit-cover-weighted carries the same twin
# to node weights and is offered everywhere. penalty is the default for
# every problem, because its bitstring already indicates
# independent-set membership and needs no decode step.
UNWEIGHTED_ROUTES = ("penalty", "profit-cover", "profit-cover-weighted")
WEIGHTED_ROUTES = ("penalty", "profit-cover-weighted")
DEFAULT_ROUTE = "penalty"

REDUCIBLE_NOTE = (
    "value-preserving reduction by the 6 proved rules in reduction/reduce.py; the solution "
    "found for what is left is extended back to the original instance"
)
MAXCUT_NOT_REDUCIBLE_NOTE = (
    "maxcut is not reduced by default: the six reduction rules apply to independent sets, and "
    "the two Max-Cut rules (reduction/reduce_maxcut.py) run only under --pipeline maxcut-reduce"
)
COVERAGE_NOT_REDUCIBLE_NOTE = (
    "maxcover has no reduction stage: the 6 independent-set reduction rules "
    "certify a vertex as forced only under an independence constraint, and coverage carries a "
    "budget constraint instead, so none of them apply; repair (reduction/repair.repair_to_budget) "
    "still runs after every solve, the way it does for the independent-set family"
)


@dataclass(frozen=True)
class ProblemClass:
    """One problem, completely described.

    goal is "maximise" or "minimise", the direction value is optimised in.
    solved_as names the core problem that does the work,
    "independent_set", "maxcut", or "coverage". uses_complement_graph
    solves on the complement graph (a clique of the original graph is an
    independent set of the complement).
    answer_from_independent_set is "same" or "other_vertices",
    how the independent set found becomes this problem's answer;
    it is "same" for maxcut and coverage, which never
    consult it. default_formulation is the QUBO route the pipeline builds
    when no route is named, and is the empty string for an engine with
    no reformulation layer.
    """

    name: str
    full_name: str
    goal: str
    solved_as: str
    uses_complement_graph: bool
    answer_from_independent_set: str
    can_reduce: bool
    why_no_reduction: str
    solvers: tuple[str, ...]
    default_solvers: tuple[str, ...]
    formulations: tuple[str, ...]
    default_formulation: str


def _independent_set_class(
    name: str, full_name: str, goal: str, complement: bool, to_solution: str, weighted: bool
) -> ProblemClass:
    return ProblemClass(
        name=name,
        full_name=full_name,
        goal=goal,
        solved_as="independent_set",
        uses_complement_graph=complement,
        answer_from_independent_set=to_solution,
        can_reduce=True,
        why_no_reduction=REDUCIBLE_NOTE,
        solvers=INDEPENDENT_SET_BACKENDS,
        default_solvers=INDEPENDENT_SET_SWEEP_DEFAULTS,
        formulations=WEIGHTED_ROUTES if weighted else UNWEIGHTED_ROUTES,
        default_formulation=DEFAULT_ROUTE,
    )


PROBLEM_CLASSES: dict[str, ProblemClass] = {
    cls.name: cls
    for cls in (
        _independent_set_class("maxis", "maximum independent set", "maximise", False, "same", False),
        _independent_set_class("mwis", "maximum weighted independent set", "maximise", False, "same", True),
        _independent_set_class("minvc", "minimum vertex cover", "minimise", False, "other_vertices", False),
        _independent_set_class("mwvc", "minimum weighted vertex cover", "minimise", False, "other_vertices", True),
        _independent_set_class("maxcl", "maximum clique", "maximise", True, "same", False),
        _independent_set_class("mwcl", "maximum weighted clique", "maximise", True, "same", True),
        ProblemClass(
            name="maxcut",
            full_name="maximum cut",
            goal="maximise",
            solved_as="maxcut",
            uses_complement_graph=False,
            answer_from_independent_set="same",
            can_reduce=False,
            why_no_reduction=MAXCUT_NOT_REDUCIBLE_NOTE,
            solvers=MAXCUT_BACKENDS,
            default_solvers=MAXCUT_SWEEP_DEFAULTS,
            formulations=(),
            default_formulation="",
        ),
        ProblemClass(
            name="maxcover",
            full_name="budgeted maximum coverage",
            goal="maximise",
            solved_as="coverage",
            uses_complement_graph=False,
            answer_from_independent_set="same",
            can_reduce=False,
            why_no_reduction=COVERAGE_NOT_REDUCIBLE_NOTE,
            solvers=COVERAGE_BACKENDS,
            default_solvers=COVERAGE_SWEEP_DEFAULTS,
            formulations=(),
            default_formulation="",
        ),
    )
}

PROBLEM_NAMES = tuple(PROBLEM_CLASSES)


def problem_class(name: str) -> ProblemClass:
    """The registry lookup every consumer routes through.

    Raises
    ------
    ValueError
        If name is not one of the problems this package solves,
        naming the allowed set.
    """
    try:
        return PROBLEM_CLASSES[name]
    except KeyError:
        raise ValueError(f"problem must be one of {PROBLEM_NAMES}, got {name!r}") from None


__all__ = [
    "COVERAGE_BACKENDS",
    "COVERAGE_SWEEP_DEFAULTS",
    "DEFAULT_ROUTE",
    "INDEPENDENT_SET_BACKENDS",
    "INDEPENDENT_SET_SWEEP_DEFAULTS",
    "MAXCUT_BACKENDS",
    "MAXCUT_SWEEP_DEFAULTS",
    "PROBLEM_CLASSES",
    "PROBLEM_NAMES",
    "ProblemClass",
    "UNWEIGHTED_ROUTES",
    "WEIGHTED_ROUTES",
    "problem_class",
]
