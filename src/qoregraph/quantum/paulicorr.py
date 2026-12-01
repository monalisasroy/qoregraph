"""Pauli correlation encoding: the machinery behind the paulicorr backend.

Every other circuit backend in this package spends 1 qubit per QUBO
variable. This module spends 1 Pauli correlation per variable instead:
variable q is read as the sign of the expectation value of a k-body
Pauli string on the circuit's output state, and the 3 C(n, k) strings
with k identical letters on n qubits hold 3 C(n, k) variables, so a
QUBO of m variables needs about m^(1/k) qubits. The construction is
Sciorilli, Borges, Patti, Garcia-Martin, Camilo, Anandkumar, and Aolita,
Nature Communications 16, 476 (2025), arXiv:2401.09421, re-derived here from the paper: the encoding set, the tanh-relaxed
loss with its regulariser, the 3-measurement-setting read-out, and the
single-flip post-processing are theirs; the ansatz's two-qubit gate and
the regulariser's scale estimate are this module's own choices, stated
where they are made.

Conventions, stated once. Qubit q is tensor axis q of the statevector
reshaped to (2,) * n; a Pauli string is a letter (X, Y, or Z) and a
support (the k qubits it acts on). The variables take the first about
m/3 supports of each letter in lexicographic order, so each of the 3
measurement settings (every qubit in the X, Y, or Z basis) reads about
a third of them. Expectation values are computed the way a device
measures them: rotate every qubit into the family's eigenbasis (H for
X, H S-dagger for Y, nothing for Z), take the outcome probabilities,
and read each correlation as the parity-weighted sum over outcomes;
expectations_dense in this module is the direct operator evaluation
the tests pin the family read-out against.

The ansatz is the paper's brickwork layout: per layer 1 single-axis
rotation per qubit (axis cycling X, Y, Z by layer) then a brick of
two-qubit gates exp(-i (a XX + b YY + c ZZ)) on alternating
nearest-neighbour pairs; the paper's Molmer-Sorensen gate is the case
b = c = 0. The circuit is built with jax.lax.scan over layer pairs so
the compiled program does not grow with depth (an unrolled build took
several minutes to compile at 11 qubits and 16 layers; the scan
compiles in about 20 seconds at any depth), and the sign matrices are
passed into the jitted function as arguments rather than captured as
constants, which XLA would otherwise constant-fold for minutes.

The loss maximises this package's QUBO f(x) = offset + sum c_v x_v +
sum Q_uv x_u x_v over x in {0, 1}^m by minimising minus its relaxation
with x_v = (1 + tanh(alpha e_v))/2, plus the paper's regulariser beta
nu [mean tanh^2(alpha e)]^2, which keeps every correlator inside the
range where every sign pattern is representable (the paper's
Supplementary Note 2). nu is the paper's "estimate of the objective's
scale": the largest |f| over PAULICORR_SCALE_SAMPLES seeded random
bitstrings, which on Max-Cut reproduces the |E|/2 scale of the paper's
Edwards-Erdos choice. alpha is swept by the solver, not fixed here.

jax is a core, direct dependency of this package (installed on a plain
`pip install -e .`, no extra needed); every function that needs it
still imports it lazily, so a future environment where jax fails to
import surfaces as SolverUnavailableError with a clear message rather
than an import-time crash for callers who never touch this backend.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from qoregraph.parameters import (
    PAULICORR_ALPHA_MULTIPLIERS_HIGH_ORDER,
    PAULICORR_ALPHA_MULTIPLIERS_LOW_ORDER,
    PAULICORR_BETA,
    PAULICORR_DEPTH_FACTOR,
    PAULICORR_SCALE_SAMPLES,
    PAULICORR_STOP_PATIENCE,
    PAULICORR_STOP_TOLERANCE,
)

PAULI = {
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}
_H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
_SDG = np.array([[1, 0], [0, -1j]])
ROTATE = {"X": _H, "Y": _H @ _SDG, "Z": np.eye(2)}


def capacity(n: int, order: int) -> int:
    """How many variables n qubits hold at compression order k: 3 C(n, k)."""
    return 3 * math.comb(n, order)


def qubits_needed(m: int, order: int) -> int:
    """The smallest n with 3 C(n, order) >= m."""
    n = order
    while capacity(n, order) < m:
        n += 1
    return n


def lowest_order_within(m: int, qubit_budget: int, max_order: int = 6) -> int:
    """The smallest compression order whose qubit need fits the budget.

    Lower order is less compression and, at a fixed qubit count, a
    larger share of the encoding set left unused; the paper's main
    results use order 2 and 3, so the default reaches for the lowest
    order the budget allows and rises only when it must.

    Raises
    ------
    ValueError
        If no order up to max_order fits, naming both numbers.
    """
    for order in range(2, max_order + 1):
        if qubits_needed(m, order) <= qubit_budget:
            return order
    raise ValueError(
        f"paulicorr cannot hold {m} variables on {qubit_budget} qubits at any order up to {max_order} "
        f"(order {max_order} holds {capacity(qubit_budget, max_order)})"
    )


def assign(m: int, n: int, order: int) -> list[tuple[str, tuple[int, ...]]]:
    """The m Pauli strings encoding variables 0 to m-1, as (letter, support) pairs.

    Raises
    ------
    ValueError
        If n qubits at this order hold fewer than m variables.
    """
    if capacity(n, order) < m:
        raise ValueError(f"{n} qubits at order {order} hold {capacity(n, order)} variables, fewer than {m}")
    per = [m // 3 + (1 if r < m % 3 else 0) for r in range(3)]
    supports = list(itertools.combinations(range(n), order))
    out = []
    for letter, count in zip("XYZ", per):
        out.extend((letter, s) for s in supports[:count])
    return out


def default_layers(m: int, n: int) -> int:
    """The depth rule: the larger of PAULICORR_DEPTH_FACTOR * n (the
    paper's Fig. 3 inset, about 1.05 n layers to pass the 0.941
    hardness ratio from the signs alone) and the depth whose parameter
    count reaches m (the paper's Table III convention), rounded up to
    an even number for the scan circuit."""
    per_layer = n_params(n, 2) / 2
    layers = max(int(math.ceil(PAULICORR_DEPTH_FACTOR * n)), int(math.ceil(m / per_layer)), 2)
    return layers + (layers % 2)


def n_params(n: int, layers: int) -> int:
    return sum(n + 3 * len(range(layer % 2, n - 1, 2)) for layer in range(layers))


def alpha_candidates(n: int, order: int) -> list[float]:
    """The alpha values the solver sweeps, multiples of n: at orders 2
    and 3 the paper's 1.5 n and twice it; at order 4 and above also
    5.5 n, the value in the authors' released example at order 6 on 11
    qubits, where the paper's printed n^floor(k/2) rule saturates the
    tanh and stalls the gradient (measured on Gset G23 before this
    module was written)."""
    mult = PAULICORR_ALPHA_MULTIPLIERS_LOW_ORDER if order <= 3 else PAULICORR_ALPHA_MULTIPLIERS_HIGH_ORDER
    return [c * n for c in mult]


def sign_matrix(n: int, supports) -> np.ndarray:
    """Rows: (-1)^(popcount(b & mask(support))) over all basis states b,
    with qubit q the bit of weight 2^(n-1-q), matching the axis order."""
    b = np.arange(2**n)
    rows = []
    for support in supports:
        mask = sum(1 << (n - 1 - q) for q in support)
        parity = np.array([bin(x & mask).count("1") & 1 for x in b])
        rows.append(1.0 - 2.0 * parity)
    return np.array(rows)


def family_groups(n: int, strings):
    """Per letter: the variable indices it holds and the sign matrix
    over its supports, in assignment order."""
    groups: dict = {}
    for idx, (letter, support) in enumerate(strings):
        groups.setdefault(letter, ([], []))
        groups[letter][0].append(idx)
        groups[letter][1].append(support)
    return {letter: (np.array(idx), sign_matrix(n, sup)) for letter, (idx, sup) in groups.items()}


def _rotate_all(psi: np.ndarray, n: int, letter: str) -> np.ndarray:
    psi_t = psi.reshape([2] * n)
    g = ROTATE[letter]
    for q in range(n):
        psi_t = np.moveaxis(np.tensordot(g, psi_t, axes=([1], [q])), 0, q)
    return psi_t.reshape(-1)


def expectations_families(psi: np.ndarray, n: int, strings) -> np.ndarray:
    """Every correlation from the 3 measurement settings, numpy."""
    ev = np.empty(len(strings))
    for letter, (idx, matrix) in family_groups(n, strings).items():
        ev[idx] = matrix @ (np.abs(_rotate_all(psi, n, letter)) ** 2)
    return ev


def expectations_dense(psi: np.ndarray, n: int, strings) -> np.ndarray:
    """<psi| Pi |psi> by the dense operator, the reference the family
    read-out is pinned against; never used by the solver."""
    out = np.empty(len(strings))
    for idx, (letter, support) in enumerate(strings):
        op = np.array([[1.0 + 0j]])
        for q in range(n):
            op = np.kron(op, PAULI[letter] if q in support else np.eye(2))
        out[idx] = np.vdot(psi, op @ psi).real
    return out


def objective_scale(qubo, model, rng: np.random.Generator) -> float:
    """nu, the paper's estimate of the objective's own scale: the largest
    f over PAULICORR_SCALE_SAMPLES random bitstrings after 1 single-flip
    pass on f each, at least 1.

    A bare random bitstring is the wrong probe on this package's
    penalised QUBOs: its f is dominated by the penalty (on the 25-bus
    coverage instance the largest |f| over random bitstrings is 677
    against a best coverage of 23), and a nu of that size makes the
    regulariser swamp the objective so every correlator is driven to
    zero and the sign read-out is empty, measured before this rule was
    written. One flip pass climbs out of the penalty region on every
    engine (to an independent set, a near-budget selection, or a
    local Max-Cut), and the largest value seen is then the objective's
    scale, which on Max-Cut is again about the paper's |E|/2.
    """
    scale = 1.0
    for _ in range(PAULICORR_SCALE_SAMPLES):
        bits = rng.integers(0, 2, size=model.n).astype(bool)
        chosen = {v for q, v in enumerate(model.vertices) if bits[q]}
        value = float(qubo.evaluate(chosen))
        for v in model.vertices:
            if v in chosen:
                chosen.discard(v)
            else:
                chosen.add(v)
            trial = float(qubo.evaluate(chosen))
            if trial > value:
                value = trial
            elif v in chosen:
                chosen.discard(v)
            else:
                chosen.add(v)
        scale = max(scale, abs(value))
    return scale


def qubo_arrays(qubo, model):
    """The QUBO's linear and quadratic coefficients as arrays over the
    model's qubit positions: c (m,), and (i, j, q) for the pairs."""
    m = model.n
    c = np.zeros(m)
    for v, coef in qubo.linear.items():
        c[model.index[v]] += coef
    pairs_i, pairs_j, pairs_q = [], [], []
    for pair, coef in qubo.quadratic.items():
        u, v = tuple(pair)
        pairs_i.append(model.index[u])
        pairs_j.append(model.index[v])
        pairs_q.append(coef)
    return c, np.array(pairs_i, dtype=int), np.array(pairs_j, dtype=int), np.array(pairs_q, dtype=float)


def relaxed_loss_numpy(ev, c, pi, pj, pq, offset, alpha, nu) -> float:
    """The loss the trainer minimises, in numpy, pinned against the JAX
    twin and against the QUBO's own evaluate at every binary corner."""
    t = np.tanh(alpha * ev)
    b = (1 + t) / 2
    f = offset + float(c @ b) + float(np.sum(pq * b[pi] * b[pj])) if pq.size else offset + float(c @ b)
    return -f + PAULICORR_BETA * nu * float(np.mean(t**2)) ** 2


def make_trainer(qubo, model, strings, n: int, layers: int, nu: float):
    """Compile the circuit, the read-out, and the loss once for this
    QUBO and return run(alpha, seed, epochs, lr) -> (expectation values,
    epochs used, final loss), so the alpha sweep and the random starts
    share 1 compiled program instead of recompiling per start.

    Adam with automatic differentiation; stops after
    PAULICORR_STOP_PATIENCE consecutive steps whose cumulative
    improvement is below PAULICORR_STOP_TOLERANCE, the paper's rule, or
    at the epoch cap, which is a horizon and is returned as the epoch
    count.

    Raises
    ------
    ImportError
        If jax is not installed; the solver converts this into
        SolverUnavailableError with the install command.
    ValueError
        If layers is odd (the scan circuit works in layer pairs).
    """
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    if layers % 2:
        raise ValueError(f"layers must be even for the scan circuit, got {layers}")

    c, pi, pj, pq = qubo_arrays(qubo, model)
    offset = float(getattr(qubo, "offset", 0.0))
    groups = family_groups(n, strings)
    letters = list(groups)
    idxs = [groups[letter][0] for letter in letters]
    mats = [jnp.array(groups[letter][1]) for letter in letters]
    rotate = {k: jnp.array(v, dtype=jnp.complex128) for k, v in ROTATE.items()}
    paulis = jnp.stack([jnp.array(PAULI[k], dtype=jnp.complex128) for k in "XYZ"])
    identity = jnp.eye(2, dtype=jnp.complex128)
    ii = jnp.kron(identity, identity)
    xx = jnp.kron(paulis[0], paulis[0])
    yy = jnp.kron(paulis[1], paulis[1])
    zz = jnp.kron(paulis[2], paulis[2])
    even_pairs = list(range(0, n - 1, 2))
    odd_pairs = list(range(1, n - 1, 2))
    n_even = n + 3 * len(even_pairs)
    per_pair = 2 * n + 3 * (len(even_pairs) + len(odd_pairs))
    c_j, pi_j, pj_j, pq_j = jnp.array(c), jnp.array(pi), jnp.array(pj), jnp.array(pq)
    has_pairs = pq.size > 0

    def apply1(psi, g, q):
        return jnp.moveaxis(jnp.tensordot(g, psi, axes=([1], [q])), 0, q)

    def two_qubit(a, b, cc):
        return (
            (jnp.cos(a) * ii - 1j * jnp.sin(a) * xx)
            @ (jnp.cos(b) * ii - 1j * jnp.sin(b) * yy)
            @ (jnp.cos(cc) * ii - 1j * jnp.sin(cc) * zz)
        )

    def one_layer(psi, angles, axis, pairs):
        p = 0
        pauli = paulis[axis]
        for q in range(n):
            g = jnp.cos(angles[p] / 2) * identity - 1j * jnp.sin(angles[p] / 2) * pauli
            psi = apply1(psi, g, q)
            p += 1
        for q in pairs:
            g = two_qubit(angles[p], angles[p + 1], angles[p + 2]).reshape(2, 2, 2, 2)
            psi = jnp.moveaxis(jnp.tensordot(g, psi, axes=([2, 3], [q, q + 1])), [0, 1], [q, q + 1])
            p += 3
        return psi

    def state(theta):
        blocks = theta.reshape(layers // 2, per_pair)

        def body(psi, xs):
            block, pair_index = xs
            psi = one_layer(psi, block[:n_even], (2 * pair_index) % 3, even_pairs)
            psi = one_layer(psi, block[n_even:], (2 * pair_index + 1) % 3, odd_pairs)
            return psi, None

        psi0 = jnp.zeros([2] * n, dtype=jnp.complex128).at[(0,) * n].set(1.0)
        psi, _ = jax.lax.scan(body, psi0, (blocks, jnp.arange(layers // 2)))
        return psi

    def expectations(psi_t, matrices):
        ev = jnp.zeros(len(strings))
        for letter, idx, matrix in zip(letters, idxs, matrices):
            phi = psi_t
            for q in range(n):
                phi = apply1(phi, rotate[letter], q)
            ev = ev.at[idx].set(matrix @ (jnp.abs(phi.reshape(-1)) ** 2))
        return ev

    def loss_of(ev, alpha):
        t = jnp.tanh(alpha * ev)
        b = (1 + t) / 2
        f = offset + c_j @ b
        if has_pairs:
            f = f + jnp.sum(pq_j * b[pi_j] * b[pj_j])
        return -f + PAULICORR_BETA * nu * jnp.mean(t**2) ** 2

    @jax.jit
    def value_and_grad(theta, alpha, matrices):
        return jax.value_and_grad(lambda th: loss_of(expectations(state(th), matrices), alpha))(theta)

    @jax.jit
    def read_out(theta, matrices):
        return expectations(state(theta), matrices)

    def run(alpha: float, seed: int, epochs: int, lr: float):
        rng = np.random.default_rng(seed)
        theta = jnp.array(rng.uniform(0, 2 * np.pi, size=n_params(n, layers)))
        mom = jnp.zeros_like(theta)
        vel = jnp.zeros_like(theta)
        b1, b2, eps = 0.9, 0.999, 1e-8
        history: list[float] = []
        for step in range(1, epochs + 1):
            val, g = value_and_grad(theta, alpha, mats)
            history.append(float(val))
            mom = b1 * mom + (1 - b1) * g
            vel = b2 * vel + (1 - b2) * g * g
            theta = theta - lr * (mom / (1 - b1**step)) / (jnp.sqrt(vel / (1 - b2**step)) + eps)
            if len(history) > PAULICORR_STOP_PATIENCE:
                if history[-PAULICORR_STOP_PATIENCE - 1] - min(history[-PAULICORR_STOP_PATIENCE:]) < PAULICORR_STOP_TOLERANCE:
                    break
        return np.array(read_out(theta, mats)), len(history), history[-1]

    return run


__all__ = [
    "alpha_candidates",
    "assign",
    "capacity",
    "default_layers",
    "expectations_dense",
    "expectations_families",
    "lowest_order_within",
    "n_params",
    "objective_scale",
    "qubits_needed",
    "qubo_arrays",
    "relaxed_loss_numpy",
    "make_trainer",
]
