"""PI-GNN: Schuetz, Brubaker, and Katzgraber's physics-inspired graph
neural network (Nature Machine Intelligence 4(4), 367-377, 2022;
arXiv:2107.01188), as an unsupervised, per-instance machine-learning
baseline.

The method trains a graph neural network directly on 1 instance, no
labelled data and no separate training set: a differentiable relaxation
of the problem's own QUBO, evaluated at continuous per-node
probabilities p_i in [0, 1] the GNN outputs rather than the discrete
x_i in {0, 1} every other solver in this package works with, is
minimised by gradient descent (here, the negative of it, since this
package's own QUBO-shaped objects are maximised, not minimised), then
the trained probabilities are thresholded to a discrete candidate and,
for the independent-set family, repaired to feasibility exactly like
every other route in this package (reduction.repair.
repair_to_independent_set). The relaxed loss is built directly from the
SAME linear and quadratic coefficients reformulate.penalty_qubo and
maxcut.maxcut_qubo already construct discretely; nothing about the
objective itself is reimplemented, only how it is evaluated (a
continuous, differentiable sum in place of a discrete, set-membership
one).

Included to measure a live and published
scientific controversy this exact method is at the centre of. Schuetz,
Brubaker, and Katzgraber's own paper reports the GNN "performs on par
or outperforms existing solvers." 2 independent replies dispute this
directly for maximum independent set: Angelini and Ricci-Tersenghi
("Modern graph neural networks do worse than classical greedy
algorithms in solving combinatorial optimization problems like maximum
independent set," Nature Machine Intelligence 5(1), 29-31, 2023) and
Boettcher ("Inability of a graph neural network heuristic to
outperform greedy algorithms in solving combinatorial optimization
problems," Nature Machine Intelligence 5(1), 24-25, 2023), with
Schuetz, Brubaker, and Katzgraber's own reply also published (Nature
Machine Intelligence 5(1), 32-34, 2023). docs/notes.md reports what was
measured here, on this package's own committed instances,
against this package's own existing greedy baseline, not which side of
that debate this implementation was built to support.

The graph-convolution architecture (a trainable per-node embedding,
several Kipf-and-Welling graph-convolution layers with the standard
symmetric-normalised-adjacency propagation rule, Kipf and Welling,
ICLR 2017, arXiv:1609.02907, a sigmoid output layer) is implemented
directly in PyTorch tensor operations here, not via a graph-learning
framework (PyTorch Geometric, DGL): the instance sizes this package
reaches (hundreds of vertices, not the millions Schuetz, Brubaker, and
Katzgraber's own paper scales to) make a dependency carrying its own
compiled extensions unnecessary weight for what a dense adjacency
matrix already does directly.

GPU-capable: every tensor
this module creates is moved to whichever device is asked for, and
PyTorch's own autograd and layer implementations run unmodified on
either CPU or CUDA. This environment has no GPU to measure a speedup
on (checked: no /dev/nvidia*, no nvidia-smi), so only
correctness is checked here (a valid, and for the independent-set
family, feasible result; loss decreasing over training; determinism
under a fixed seed on the same device), the same standard run.py's own
--jobs flag was held to when this environment's own single CPU core
could not show a speedup either.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PIGNNResult:
    """The outcome of 1 PI-GNN training run: the decoded (not yet
    repaired) candidate, the final training loss (in this package's own
    maximising convention, so higher is better, matching qubo.evaluate),
    and the loss history, 1 value per epoch, for a caller wanting to
    confirm training improved rather than trusting it blindly.
    """

    decoded: frozenset
    final_value: float
    loss_history: list


def _normalised_adjacency(graph, vertices):
    """D^(-1/2) (A + I) D^(-1/2), the Kipf-and-Welling renormalised
    propagation matrix, as a plain (n, n) array; kept independent of
    torch so it can be built once, cheaply, with networkx and numpy
    before any tensor is created.
    """
    import networkx as nx
    import numpy as np

    adjacency = nx.to_numpy_array(graph, nodelist=vertices)
    adjacency_with_self_loops = adjacency + np.eye(len(vertices))
    degree = adjacency_with_self_loops.sum(axis=1)
    d_inv_sqrt = np.diag(1.0 / np.sqrt(degree))
    return d_inv_sqrt @ adjacency_with_self_loops @ d_inv_sqrt


def _continuous_qubo_tensors(qubo, index, device):
    """The same linear and quadratic coefficients qubo.evaluate reads
    off a discrete set, as plain tensors indexed by vertex position,
    so a continuous p in [0, 1]^n can be evaluated differentiably: the
    exact same sum, at continuous rather than discrete values, with no
    change to the coefficients themselves."""
    import torch

    n = len(index)
    linear_vec = torch.zeros(n, dtype=torch.float32, device=device)
    for v, c in qubo.linear.items():
        linear_vec[index[v]] = float(c)
    edge_i, edge_j, edge_c = [], [], []
    for pair, c in qubo.quadratic.items():
        u, v = tuple(pair)
        edge_i.append(index[u])
        edge_j.append(index[v])
        edge_c.append(float(c))
    edge_i_t = torch.tensor(edge_i, dtype=torch.long, device=device)
    edge_j_t = torch.tensor(edge_j, dtype=torch.long, device=device)
    edge_c_t = torch.tensor(edge_c, dtype=torch.float32, device=device)
    return linear_vec, edge_i_t, edge_j_t, edge_c_t


def _continuous_qubo_value(p, linear_vec, edge_i, edge_j, edge_c):
    """sum_v linear[v] * p_v + sum_(u,v) quadratic[(u, v)] * p_u * p_v,
    the exact continuous relaxation of qubo.evaluate at p in [0, 1]^n
    rather than x in {0, 1}^n."""
    import torch

    linear_term = torch.sum(linear_vec * p)
    quadratic_term = torch.sum(edge_c * p[edge_i] * p[edge_j])
    return linear_term + quadratic_term


def pi_gnn_solve(
    graph,
    qubo,
    device: str = "cpu",
    hidden_dim: int = 32,
    num_layers: int = 2,
    epochs: int = 300,
    lr: float = 1e-2,
    seed: int = 1,
) -> PIGNNResult:
    """Train a PI-GNN directly on graph to maximise qubo.evaluate's own
    continuous relaxation, and return the decoded (not yet repaired)
    candidate.

    graph supplies the message-passing structure (its normalised
    adjacency); qubo supplies the objective being relaxed (any object
    with.vertices,.linear,.quadratic, matching reformulate.QUBO or
    maxcut.CutObjective). The 2 are usually built from the same graph,
    but are accepted separately since a caller solving Max-Cut on a
    complemented graph (MAXCL, MWCL) may want the GNN to propagate over
    the graph the objective is defined on.

    epochs defaults to 300 because a
    smaller value measured as unreliable: at 200 epochs on a checked
    18-vertex Erdos-Renyi graph, the continuous loss was still
    improving but every node's output probability stayed under the 0.5
    decode threshold for some random initialisations, decoding to the
    empty set even though training itself was not stuck. This is a
    property of a threshold-decoded, continuously relaxed
    objective, not a defect in this wrapper, and it is exactly the kind
    of sensitivity docs/notes.md reports rather than papers over with a
    default chosen only for how round it looks.

    Raises
    ------
    ValueError
        If device="cuda" is requested but torch.cuda.is_available() is
        False on this machine, epochs < 1, or hidden_dim or num_layers
        < 1.
    """
    import torch
    import torch.nn as nn

    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError(
            "device='cuda' requested but torch.cuda.is_available() is False on this machine"
        )
    if epochs < 1:
        raise ValueError(f"epochs must be at least 1, got {epochs}")
    if hidden_dim < 1:
        raise ValueError(f"hidden_dim must be at least 1, got {hidden_dim}")
    if num_layers < 1:
        raise ValueError(f"num_layers must be at least 1, got {num_layers}")

    torch.manual_seed(seed)

    vertices = list(graph.nodes)
    n = len(vertices)
    if n == 0:
        return PIGNNResult(decoded=frozenset(), final_value=qubo.evaluate(frozenset()), loss_history=[])
    index = {v: i for i, v in enumerate(vertices)}

    a_hat = torch.tensor(_normalised_adjacency(graph, vertices), dtype=torch.float32, device=device)
    linear_vec, edge_i, edge_j, edge_c = _continuous_qubo_tensors(qubo, index, device)

    class _GraphConvolution(nn.Module):
        def __init__(self, in_dim, out_dim):
            super().__init__()
            self.linear = nn.Linear(in_dim, out_dim)

        def forward(self, a_hat, h):
            return self.linear(a_hat @ h)

    class _PIGNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Parameter(torch.randn(n, hidden_dim))
            self.hidden_layers = nn.ModuleList(
                [_GraphConvolution(hidden_dim, hidden_dim) for _ in range(max(0, num_layers - 1))]
            )
            self.output_layer = _GraphConvolution(hidden_dim, 1)
            self.activation = nn.ReLU()

        def forward(self, a_hat):
            h = self.embedding
            for layer in self.hidden_layers:
                h = self.activation(layer(a_hat, h))
            return torch.sigmoid(self.output_layer(a_hat, h)).squeeze(-1)

    model = _PIGNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    loss_history = []
    for _ in range(epochs):
        optimizer.zero_grad()
        p = model(a_hat)
        relaxed_value = _continuous_qubo_value(p, linear_vec, edge_i, edge_j, edge_c)
        loss = -relaxed_value
        loss.backward()
        optimizer.step()
        loss_history.append(float(relaxed_value.item()))

    with torch.no_grad():
        p_final = model(a_hat).cpu().numpy()

    decoded = frozenset(vertices[i] for i in range(n) if p_final[i] > 0.5)
    return PIGNNResult(decoded=decoded, final_value=qubo.evaluate(decoded), loss_history=loss_history)


__all__ = ["PIGNNResult", "pi_gnn_solve"]
