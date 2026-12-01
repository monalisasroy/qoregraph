"""Everything about problems, under the name a reader expects and
mirroring the repository's problems/ data directory: the declarative
registry (classes.py), the instance loader (instances.py), the graph
file loaders for DIMACS and .npy adjacency input (loaders.py), and the
synthetic ensembles (generators.py). problems/README.md at the
repository root states the accepted input forms exactly, so a reader
can supply a graph of their own as a .npy file and run. Common names
are re-exported here, so the usual imports read as
from qoregraph.problems import problem_class, load_problem."""

from qoregraph.problems.classes import (
    PROBLEM_CLASSES,
    PROBLEM_NAMES,
    ProblemClass,
    problem_class,
)
from qoregraph.problems.instances import ProblemInstance, load_problem, problem_paths

__all__ = [
    "PROBLEM_CLASSES",
    "PROBLEM_NAMES",
    "ProblemClass",
    "ProblemInstance",
    "load_problem",
    "problem_class",
    "problem_paths",
]
