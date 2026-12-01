"""Problem instances: the input boundary. Lives in qoregraph.problems
beside classes.py, the registry it validates against; see classes.py
for why this subpackage mirrors the problems/ data directory's name.

A committed TOML file names a run completely: which problem, which
graph, which reformulation route, and which solver. Validation happens
here, at the boundary where an instance enters, and nowhere else: an
unrecognised field is rejected with a message naming the offending
field and the allowed set, so a misspelled field errors instead of
silently falling back to a default and running with the wrong
parameter. Every other module trusts a ProblemInstance once
load_problem has returned one.

A graph comes from exactly one source: generator names a synthetic
ensemble (erdos_renyi needs n and p; random_regular needs n and d), or
file names an instance on disk, read through loaders.py. weights names
a text file with one node weight per line in vertex order, for
instances whose weights are data rather than synthetic. weight_seed is
independent of the source and, when given, assigns node weight
through a fixed scheme, described at assign_synthetic_weights, so a
generated or loaded unweighted graph can still exercise MWIS and MWCL.
"""

from __future__ import annotations

import math
import pathlib
import random
import tomllib
from dataclasses import dataclass

import networkx as nx

from qoregraph.problems import generators
from qoregraph.problems.loaders import load_dimacs_graph, load_npy_adjacency
from qoregraph.problems.classes import PROBLEM_NAMES, problem_class

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


class InstanceNotFoundError(ValueError):
    """A named instance has no TOML file under problems/."""


def _resolve(path) -> pathlib.Path:
    """A relative instance path, read from the working directory if it
    exists there and from the repository root otherwise, so an instance
    loads from any working directory."""
    candidate = pathlib.Path(path)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    from_root = _REPO_ROOT / candidate
    return from_root if from_root.exists() else candidate

# Problem names, valid backends, and valid reformulation routes are
# read from the problem-class registry (problems/classes.py), the
# one declarative record per problem; this loader validates against
# the registry rather than restating it. PROBLEMS stays exported for
# its existing readers.
PROBLEMS = PROBLEM_NAMES
GENERATORS = ("erdos_renyi", "random_regular")

ALLOWED_FIELDS = {
    "name",
    "problem",
    "generator",
    "file",
    "n",
    "p",
    "d",
    "seed",
    "weight_seed",
    "weights",
    "reformulation",
    "solver",
    "output",
    "budget",
}

# Defaults read from qoregraph.parameters, the single source of truth;
# re-exported under their existing names for their existing readers.
from qoregraph.parameters import DEFAULT_SEED, DEFAULT_SOLVER  # noqa: E402
DEFAULT_OUTPUT = "results"

SYNTHETIC_WEIGHT_LO = 1
SYNTHETIC_WEIGHT_HI = 10


@dataclass(frozen=True)
class ProblemInstance:
    """One validated run: a problem label, a graph source, and solve controls."""

    name: str
    problem: str
    generator: str | None
    file: str | None
    n: int | None
    p: float | None
    d: int | None
    seed: int
    weight_seed: int | None
    weights: str | None
    reformulation: str
    solver: str
    output: str
    budget: int | None = None

    def build_graph(self) -> nx.Graph:
        """Materialise the graph this instance names, weights included."""
        if self.generator == "erdos_renyi":
            graph = generators.erdos_renyi(self.n, self.p, self.seed)
        elif self.generator == "random_regular":
            graph = generators.random_regular(self.n, self.d, self.seed)
        elif str(self.file).endswith(".npy"):
            graph = load_npy_adjacency(_resolve(self.file))
        else:
            graph = load_dimacs_graph(_resolve(self.file))
        if self.weight_seed is not None:
            assign_synthetic_weights(graph, self.weight_seed)
        if self.weights is not None:
            assign_weights_from_file(graph, _resolve(self.weights))
        return graph


def assign_synthetic_weights(graph: nx.Graph, weight_seed: int) -> None:
    """Assign a node weight to every vertex, in place, from a fixed scheme.

    Weights are integers drawn uniformly from [SYNTHETIC_WEIGHT_LO,
    SYNTHETIC_WEIGHT_HI], assigned in the order graph.nodes iterates,
    from a random.Random seeded with weight_seed, so the same seed on
    the same graph always assigns the same weights.
    """
    rng = random.Random(weight_seed)
    for v in graph.nodes:
        graph.nodes[v]["weight"] = float(rng.randint(SYNTHETIC_WEIGHT_LO, SYNTHETIC_WEIGHT_HI))


def assign_weights_from_file(graph: nx.Graph, weights_path) -> None:
    """Assign a node weight to every vertex, in place, from a text file.

    The file carries one weight per line, in vertex order 0 .. n-1, the
    order the loaders already assign. The count is checked against the
    graph exactly, and every value must parse as a finite positive
    float, so a weights file written for a different graph, a truncated
    file, or a malformed line is rejected with the offending property
    named rather than silently misassigning weights.
    """
    path = pathlib.Path(weights_path)
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    n = graph.number_of_nodes()
    if len(lines) != n:
        raise ValueError(
            f"weights file {path} carries {len(lines)} values for a graph of {n} vertices"
        )
    values: list[float] = []
    for i, line in enumerate(lines):
        try:
            value = float(line)
        except ValueError as exc:
            raise ValueError(f"weights file {path}, line {i + 1}: {line!r} is not a number") from exc
        if not math.isfinite(value) or value <= 0:
            raise ValueError(
                f"weights file {path}, line {i + 1}: weight must be a finite positive number, got {line!r}"
            )
        values.append(value)
    for v, value in zip(sorted(graph.nodes), values):
        graph.nodes[v]["weight"] = value


def load_problem(path) -> ProblemInstance:
    """Load and validate one TOML problem instance.

    Raises
    ------
    ValueError
        On an unrecognised field, a declared name that does not equal
        the file stem, an unknown problem, generator, reformulation, or solver
        name, a source that is neither exactly 1 of generator or file,
        or a generator missing the parameters it needs.
    """
    path = pathlib.Path(path)
    data = tomllib.loads(path.read_text(encoding="utf-8"))

    unknown = sorted(set(data) - ALLOWED_FIELDS)
    if unknown:
        raise ValueError(
            f"unrecognised problem field(s): {', '.join(unknown)}. "
            f"allowed fields: {', '.join(sorted(ALLOWED_FIELDS))}"
        )

    name = str(data.get("name", path.stem))
    if name != path.stem:
        # The name is what the output tag is derived from, so a name that
        # disagrees with the file writes its results under a heading the
        # caller did not ask for, and a sweep over several instances can
        # then collide 2 of them under 1 tag with no error to catch it.
        raise ValueError(
            f"instance name must equal the file stem: {path.name} declares name = "
            f"{name!r}, expected {path.stem!r}. Omit the field to take the stem."
        )

    problem = str(data.get("problem", ""))
    cls = problem_class(problem)  # raises "problem must be one of ..." for an unknown name

    generator = data.get("generator")
    file = data.get("file")
    if (generator is None) == (file is None):
        raise ValueError("exactly one of 'generator' or 'file' must be given")
    if generator is not None and generator not in GENERATORS:
        raise ValueError(f"generator must be one of {GENERATORS}, got {generator!r}")

    n = data.get("n")
    p = data.get("p")
    d = data.get("d")
    if generator == "erdos_renyi":
        if n is None or p is None:
            raise ValueError("generator 'erdos_renyi' needs both 'n' and 'p'")
        if d is not None:
            raise ValueError("generator 'erdos_renyi' does not take 'd'")
        n, p = int(n), float(p)
    elif generator == "random_regular":
        if n is None or d is None:
            raise ValueError("generator 'random_regular' needs both 'n' and 'd'")
        if p is not None:
            raise ValueError("generator 'random_regular' does not take 'p'")
        n, d = int(n), int(d)
    elif file is not None:
        if n is not None or p is not None or d is not None:
            raise ValueError("'n', 'p', and 'd' are generator parameters and do not apply to 'file'")

    reformulation = str(data.get("reformulation", cls.default_formulation))
    if cls.formulations:
        if reformulation not in cls.formulations:
            raise ValueError(
                f"reformulation must be one of {cls.formulations} for {problem}, got {reformulation!r}"
            )
    elif "reformulation" in data:
        # A problem with no reformulation layer (maxcut) rejects an
        # explicitly named route rather than carrying a field nothing
        # reads; the unnamed default stays recorded, as before, so the
        # instance record's shape is unchanged for every reader.
        raise ValueError(f"{problem} has no reformulation layer; remove the 'reformulation' field")

    solver = str(data.get("solver", DEFAULT_SOLVER))
    if solver not in cls.solvers:
        raise ValueError(f"solver must be one of {cls.solvers} for {problem}, got {solver!r}")

    weight_seed = data.get("weight_seed")
    if weight_seed is not None:
        weight_seed = int(weight_seed)

    weights = data.get("weights")
    if weights is not None:
        weights = str(weights)
        if weight_seed is not None:
            # 2 weight assignments on 1 graph is a contradiction, not a
            # layering: the second silently overwrites the first, so the
            # combination is rejected at the boundary.
            raise ValueError("'weights' and 'weight_seed' both assign node weights; give one")

    seed = int(data.get("seed", DEFAULT_SEED))

    budget = data.get("budget")
    if problem == "maxcover":
        if budget is None:
            raise ValueError("problem 'maxcover' needs 'budget'")
        budget = int(budget)
        if budget < 1:
            raise ValueError(f"'budget' must be a positive integer, got {budget}")
    elif budget is not None:
        # The independent-set family accepts an optional budget too (a
        # cardinality cap repaired by reduction.repair.
        # repair_to_independent_set_with_budget, not solved by a new
        # penalty term; see that function's own docstring for why a
        # repair-level cap was chosen). maxcut has no meaningful
        # budget (every bitstring is already a feasible cut) and keeps
        # refusing one.
        if cls.solved_as != "independent_set":
            raise ValueError(
                f"'budget' applies only to problem 'maxcover' or the independent-set family, not {problem!r}"
            )
        budget = int(budget)
        if budget < 1:
            raise ValueError(f"'budget' must be a positive integer, got {budget}")

    return ProblemInstance(
        name=name,
        problem=problem,
        generator=generator,
        file=file,
        n=n,
        p=p,
        d=d,
        seed=seed,
        weight_seed=weight_seed,
        weights=weights,
        reformulation=reformulation,
        solver=solver,
        output=str(data.get("output", DEFAULT_OUTPUT)),
        budget=budget,
    )


def problem_paths(names: list[str], directory) -> list[pathlib.Path]:
    """Resolve named instances under directory; the name "all" expands to
    every file anywhere under directory, not only its top level.

    A bare name is tried at the top level first, unchanged from before,
    and, only if not found there, searched for recursively, so a family
    stored in its own subdirectory (gridcover, mosetti) is reachable by
    short name exactly as a top-level instance already was. A name found
    in more than 1 subdirectory is refused by name rather than silently
    picking one. A name already qualified with a subfolder
    (gridcover/name) or ending .toml is resolved exactly as given,
    unchanged from before.
    """
    directory = pathlib.Path(directory)
    paths: list[pathlib.Path] = []
    for name in names:
        if name == "all":
            paths.extend(sorted(directory.rglob("*.toml")))
            continue
        if str(name).endswith(".toml"):
            candidate = pathlib.Path(name)
            if not candidate.is_file():
                raise ValueError(f"problem instance not found: {candidate}")
            paths.append(candidate)
            continue
        top_level = directory / f"{name}.toml"
        if top_level.is_file():
            paths.append(top_level)
            continue
        matches = sorted(directory.rglob(f"{name}.toml"))
        if len(matches) == 1:
            paths.append(matches[0])
        elif len(matches) > 1:
            found_in = ", ".join(str(m.relative_to(directory)) for m in matches)
            raise ValueError(f"problem instance {name!r} found in more than 1 place: {found_in}")
        else:
            raise InstanceNotFoundError(f"problem instance not found: {top_level}")
    return paths


__all__ = [
    "GENERATORS",
    "PROBLEMS",
    "ProblemInstance",
    "assign_synthetic_weights",
    "assign_weights_from_file",
    "load_problem",
    "problem_paths",
]
