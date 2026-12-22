"""Gate cutting with one ancilla per side, by two simultaneous Hadamard tests.

A bipartite unitary written as :math:`U = \\sum_i c_i V_i \\otimes W_i` with
:math:`c_i > 0` and :math:`V_i, W_i` local unitaries is cut with sampling overhead

.. math::

    \\phi = 2 \\lVert c \\rVert_1^2 - \\lVert c \\rVert_2^2,

which is the optimal gamma for every two-qubit gate. The decomposition of several gates
between the same two subcircuits is the product of theirs, so they can be cut together
with a single ancilla on each side, whatever lies between them. For ``k`` CNOT gates
that costs :math:`2^{k+1} - 1` against :math:`3^k`.

The construction is Sec. 3.4 of A. W. Harrow and A. Lowe, "Optimal quantum circuit
cuts with application to clustered Hamiltonian simulation", PRX Quantum 6, 010316
(2025), `arXiv:2403.01018 <https://arxiv.org/abs/2403.01018>`_. Terms ``(i, j)`` and
``(j, i)`` have the same expectation value, so only ``i < j`` are kept, at twice the
coefficient. See ``docs/theory/Hadamard_test_derivation.md``.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
from qiskit.circuit import Gate, QuantumCircuit
from qiskit.circuit.library import CZGate
from qiskit.synthesis import TwoQubitBasisDecomposer, TwoQubitWeylDecomposition

from QCut.errors.qcuterror import QCutError
from QCut.qpd.qpd_generate import DEFAULT_TOL, _merged_gate, u_from_kak

_PAULIS = (
    np.eye(2, dtype=complex),
    np.array([[0, 1], [1, 0]], dtype=complex),
    np.array([[0, -1j], [1j, 0]], dtype=complex),
    np.array([[1, 0], [0, -1]], dtype=complex),
)

#: One gate's local decomposition: ``(c, operator on qubit 0, operator on qubit 1)``.
LocalTerm = tuple[float, np.ndarray, np.ndarray]


def local_terms(gate: Gate, tol: float = DEFAULT_TOL) -> list[LocalTerm]:
    """Write a two-qubit gate as a positive sum of products of local unitaries.

    The Weyl decomposition gives :math:`\\sum_\\alpha u_\\alpha
    (K_1 \\sigma_\\alpha K_2) \\otimes (K_1' \\sigma_\\alpha K_2')`. The phase of each
    :math:`u_\\alpha` goes into the qubit-0 operator, and the global phase is dropped,
    since every term carries it.

    Raises:
        QCutError: the gate is not two-qubit, or has no bound matrix.
    """
    if gate.num_qubits != 2:
        raise QCutError(f"a Hadamard-test cut needs a two-qubit gate, got {gate.name}")
    try:
        matrix = gate.to_matrix()
    except Exception as exc:
        raise QCutError(
            f"could not get a matrix for gate '{gate.name}'. Bind its parameters "
            "before generating the experiment circuits."
        ) from exc

    weyl = TwoQubitWeylDecomposition(matrix)
    u = u_from_kak(weyl.a, weyl.b, weyl.c)
    terms = []
    for coefficient, pauli in zip(u, _PAULIS):
        if abs(coefficient) < tol:
            continue
        phase = coefficient / abs(coefficient)
        # Qiskit puts qubit 0 on the right of the tensor product, so it takes the "r"
        # locals.
        on_0 = phase * weyl.K1r @ pauli @ weyl.K2r
        on_1 = weyl.K1l @ pauli @ weyl.K2l
        terms.append((float(abs(coefficient)), on_0, on_1))
    return terms


def gamma_hadamard(per_cut: list[list[LocalTerm]]) -> float:
    """Return the sampling overhead of cutting ``per_cut`` together."""
    l1 = math.prod(sum(c for c, _, _ in terms) for terms in per_cut)
    l2 = math.prod(sum(c * c for c, _, _ in terms) for terms in per_cut)
    return float(2 * l1**2 - l2)


def term_count(per_cut: list[list[LocalTerm]]) -> int:
    """Return how many terms :func:`hadamard_qpd` gives for ``per_cut``."""
    return math.prod(len(terms) for terms in per_cut) ** 2


_TO_CZ = TwoQubitBasisDecomposer(CZGate(), euler_basis="U")


def _select(on_0: np.ndarray, on_1: np.ndarray, cache: dict) -> QuantumCircuit:
    """``on_0`` on the data qubit if the ancilla is 0, ``on_1`` if it is 1.

    Ancilla first, data second, as every block's qubits are. The two branches are
    ``on_0`` and ``on_1`` exactly, not up to phase, because the phase between them is
    what the Hadamard test reads.

    Both come from one gate's Weyl decomposition, so ``on_0^dagger on_1`` is a Pauli
    up to a phase and a change of basis, and switching it on is one CZ between
    single-qubit gates. Written that way, the CZ can go where routing put a stand-in.

    Raises:
        QCutError: the switch took more than one CZ.
    """
    key = (on_0.round(12).tobytes(), on_1.round(12).tobytes())
    if key not in cache:
        # Little-endian, so the ancilla (qubit 0 of the block) is the low bit.
        matrix = np.zeros((4, 4), dtype=complex)
        matrix[0::2, 0::2] = on_0
        matrix[1::2, 1::2] = on_1
        circuit = _TO_CZ(matrix)
        if circuit.count_ops().get("cz", 0) > 1:
            raise QCutError("a Hadamard-test switch needed more than one CZ")
        cache[key] = circuit
    return cache[key]


def _block(
    on_0: np.ndarray,
    on_1: np.ndarray,
    controlled: bool,
    opens: int | None,
    closes: bool,
    cache: dict,
) -> QuantumCircuit:
    """One cut's operation on one side, on ``(ancilla, data)``.

    ``opens`` is the Hadamard-test setting ``g`` when this is the side's first cut, and
    ``closes`` whether it is the last, in which case the ancilla is measured.
    """
    block = QuantumCircuit(2, 1 if closes else 0, name="HT")
    if opens is not None:
        block.h(0)
        if opens:
            block.s(0)
    if controlled:
        block.compose(_select(on_0, on_1, cache), [0, 1], inplace=True)
    else:
        local = _merged_gate(on_0)
        if local is not None:
            block.append(local, [1])
    if closes:
        block.h(0)
        block.measure(0, 0)
    return block


def hadamard_qpd(
    per_cut: list[list[LocalTerm]],
    sides: tuple[tuple[tuple[int, int], ...], ...],
) -> list[dict]:
    """Build the terms of a group of cuts cut together.

    Args:
        per_cut: each cut's :func:`local_terms`, indexed by its position in the group.
        sides: per bundle side, ``(position in the group, operator index)`` for each of
            its cuts in circuit order. The operator index says which qubit of the gate
            the side holds.

    Returns:
        A list of ``{"op_0", "op_1", "c"}`` terms whose ``op_b`` is a tuple holding one
        block per cut of bundle side ``b``, in the order of ``sides[b]``. Every block
        acts on ``(ancilla, data)``. The first opens the Hadamard test and the last
        measures the ancilla, except in the ``i == j`` terms, which leave it alone.
    """
    cache: dict = {}
    indices = list(itertools.product(*(range(len(terms)) for terms in per_cut)))
    terms = [hadamard_term(per_cut, sides, (i, i, None), cache) for i in indices]
    for left, right in itertools.combinations(indices, 2):
        for g in (0, 1):
            terms.append(hadamard_term(per_cut, sides, (left, right, g), cache))
    return terms


#: Names one term of :func:`hadamard_qpd`: ``(i, j, g)``, with ``i`` and ``j`` one
#: :func:`local_terms` index per cut, ``i < j``, and ``g`` the Hadamard-test setting.
#: The ``i == j`` terms have ``g = None``.
TermKey = tuple[tuple[int, ...], tuple[int, ...], "int | None"]


def hadamard_term(
    per_cut: list[list[LocalTerm]],
    sides: tuple[tuple[tuple[int, int], ...], ...],
    key: TermKey,
    cache: dict,
) -> dict:
    """Build the term of :func:`hadamard_qpd` named by ``key``.

    ``cache`` holds the synthesised switches between calls.
    """
    left, right, g = key
    weight_left = math.prod(per_cut[cut][i][0] for cut, i in enumerate(left))
    weight_right = math.prod(per_cut[cut][j][0] for cut, j in enumerate(right))

    def side_blocks(members) -> tuple[QuantumCircuit, ...]:
        blocks = []
        for position, (cut, operator) in enumerate(members):
            blocks.append(
                _block(
                    per_cut[cut][left[cut]][1 + operator],
                    per_cut[cut][right[cut]][1 + operator],
                    controlled=g is not None and left[cut] != right[cut],
                    opens=g if position == 0 else None,
                    closes=g is not None and position == len(members) - 1,
                    cache=cache,
                )
            )
        return tuple(blocks)

    if g is None:
        c = weight_left**2
    else:
        c = (-1) ** g * 2 * weight_left * weight_right
    return {"op_0": side_blocks(sides[0]), "op_1": side_blocks(sides[1]), "c": c}


def sample_hadamard_terms(
    per_cut: list[list[LocalTerm]], size: int, rng: np.random.Generator
) -> list[TermKey]:
    """Draw ``size`` terms of :func:`hadamard_qpd` with probability proportional to |c|.

    Nothing is built, so the group can be far larger than its term list could be. The
    weights are products over the cuts, so each index is drawn cut by cut. A term with
    ``i == j`` has weight :math:`c_i^2`, and one with ``i < j`` has :math:`2 c_i c_j`
    for each of the two settings. So with probability
    :math:`2(\\lVert c \\rVert_1^2 - \\lVert c \\rVert_2^2) / \\phi` a draw takes two
    independent indices with weights :math:`c`, redrawn while equal, and a random
    setting. Otherwise it takes one index with weights :math:`c^2`. With the redraws,
    a draw takes at most two pairs on average.
    """
    weights = [np.array([c for c, _, _ in terms]) for terms in per_cut]
    l1 = math.prod(float(w.sum()) for w in weights)
    l2 = math.prod(float((w * w).sum()) for w in weights)
    if all(len(w) == 1 for w in weights):
        pairs = np.zeros(size, dtype=bool)
    else:
        pairs = rng.random(size) < 2 * (l1**2 - l2) / (2 * l1**2 - l2)

    def indices(p: list[np.ndarray], count: int) -> np.ndarray:
        return np.column_stack(
            [rng.choice(len(w), size=count, p=w / w.sum()) for w in p]
        )

    keys: list = [None] * size
    diagonal = np.flatnonzero(~pairs)
    for at, i in zip(diagonal, indices([w * w for w in weights], len(diagonal))):
        keys[at] = (tuple(i.tolist()), tuple(i.tolist()), None)

    wanted = np.flatnonzero(pairs)
    found: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    while len(found) < len(wanted):
        count = len(wanted) - len(found)
        lefts, rights = indices(weights, count), indices(weights, count)
        for i, j in zip(lefts, rights):
            i, j = tuple(i.tolist()), tuple(j.tolist())
            if i != j:
                found.append((min(i, j), max(i, j)))
    for at, (i, j), g in zip(wanted, found, rng.integers(2, size=len(wanted))):
        keys[at] = (i, j, int(g))
    return keys
