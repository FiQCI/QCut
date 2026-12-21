"""Tests for cutting gates with an ancilla on each side, by two Hadamard tests."""

import itertools
from collections import Counter

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Gate, Measure
from qiskit.circuit.library import (
    CPhaseGate,
    CXGate,
    CZGate,
    RXXGate,
    RZZGate,
    SwapGate,
    UnitaryGate,
    iSwapGate,
)
from qiskit.providers import JobStatus
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import Operator, Pauli, Statevector, random_unitary
from qiskit.synthesis import TwoQubitWeylDecomposition
from qiskit.transpiler import CouplingMap
from qiskit_aer import AerSimulator

import QCut as ck
from QCut import CutOptions, cutGate
from QCut.errors.qcuterror import QCutError
from QCut.qpd.bundle import locate_ancillas, locate_placeholders
from QCut.qpd.qpd_generate import gamma_optimal, u_from_kak
from QCut.qpd.qpd_hadamard import (
    gamma_hadamard,
    hadamard_qpd,
    hadamard_term,
    local_terms,
    sample_hadamard_terms,
    term_count,
)
from QCut.transpilation.stand_ins import claim_stand_ins
from QCut.transpilation.transpile_cut_circuits import _check_ancillas
from QCut.utils.circuit import NonCommutingGate

GATES = [
    CZGate(),
    CXGate(),
    RZZGate(0.7),
    CPhaseGate(1.1),
    SwapGate(),
    iSwapGate(),
    UnitaryGate(random_unitary(4, seed=5)),
]

#: Every check here is exact, so the tolerance only absorbs rounding.
EXACT = 1e-10

_PROJECTORS = (np.diag([1, 0]).astype(complex), np.diag([0, 1]).astype(complex))


def _exact_counts(circuit: QuantumCircuit, shots: int) -> dict[str, float]:
    """Counts as the exact outcome probabilities times ``shots``.

    Each measurement splits every branch in two, and the branches are kept apart, so a
    mid-circuit measurement and a reused classical bit are both handled.
    """
    branches = [
        ((0,) * circuit.num_clbits, Statevector.from_int(0, 2**circuit.num_qubits))
    ]
    for instruction in circuit.data:
        name = instruction.operation.name
        qargs = [circuit.find_bit(q).index for q in instruction.qubits]
        if name in ("barrier", "delay"):
            continue
        if name == "measure":
            clbit = circuit.find_bit(instruction.clbits[0]).index
            split = []
            for bits, state in branches:
                for outcome in (0, 1):
                    new = state.evolve(Operator(_PROJECTORS[outcome]), qargs)
                    if np.linalg.norm(new.data) > 1e-14:
                        key = list(bits)
                        key[clbit] = outcome
                        split.append((tuple(key), new))
            branches = split
            continue
        # A MOVE swaps a qubit's state with the resonator's, which holds |0> otherwise.
        operator = Operator(SwapGate() if name == "move" else instruction.operation)
        branches = [(bits, state.evolve(operator, qargs)) for bits, state in branches]

    counts: dict[str, float] = {}
    for bits, state in branches:
        key = " ".join(
            "".join(str(bits[circuit.find_bit(b).index]) for b in reversed(register))
            for register in reversed(circuit.cregs)
        )
        weight = float(np.vdot(state.data, state.data).real) * shots
        counts[key] = counts.get(key, 0.0) + weight
    return counts


class _ExactJob:
    def __init__(self, counts):
        self._counts = counts

    def result(self):
        return self

    def get_counts(self, index=0):
        return self._counts[index]

    def status(self):
        return JobStatus.DONE


class _ExactBackend(AerSimulator):
    """Runs circuits without shot noise, so a reconstruction can be checked exactly."""

    def run(self, circuits, shots=1024, **_options):
        circuits = circuits if isinstance(circuits, (list, tuple)) else [circuits]
        circuits = [c[0] if isinstance(c, tuple) else c for c in circuits]
        return _ExactJob([_exact_counts(c, shots) for c in circuits])


def _two_pieces(cuts, cut=True, between=True) -> QuantumCircuit:
    """Pieces {0, 1} and {2, 3} joined by ``cuts``, with local gates between them."""
    circuit = QuantumCircuit(4)
    for qubit in range(4):
        circuit.ry(0.3 + 0.37 * qubit, qubit)
    circuit.cx(0, 1)
    circuit.cx(2, 3)
    for index, entry in enumerate(cuts):
        gate, qubits = entry if isinstance(entry, tuple) else (entry, (1, 2))
        if index and between:
            circuit.rx(0.7, 1)
            circuit.ry(0.5, 2)
            circuit.cx(0, 1)
        if cut:
            circuit.append(**cutGate(gate, *qubits))
        else:
            circuit.append(gate, list(qubits))
    circuit.ry(0.2, 0)
    circuit.rx(0.9, 3)
    return circuit


def _chain(cut=True) -> QuantumCircuit:
    """Pieces {0, 1}, {2, 3} and {4, 5}, two sequential CZs across each boundary."""
    circuit = QuantumCircuit(6)
    for qubit in range(6):
        circuit.ry(0.3 + 0.37 * qubit, qubit)
    for pair in ((0, 1), (2, 3), (4, 5)):
        circuit.cx(*pair)
    for _ in range(2):
        for pair in ((1, 2), (3, 4)):
            if cut:
                circuit.append(**cutGate(CZGate(), *pair))
            else:
                circuit.cz(*pair)
        circuit.rx(0.6, 1)
        circuit.ry(0.4, 2)
        circuit.cx(2, 3)
        circuit.rx(0.3, 4)
    return circuit


def _observables(width: int) -> list[str]:
    rng = np.random.default_rng(1)
    return ["Z" * width, "X" * width] + [
        "".join(rng.choice(list("IXYZ"), size=width)) for _ in range(4)
    ]


def _check_exact(marked, plain, options=None, backend=None):
    """Cut ``marked``, run it without shot noise and compare with ``plain``."""
    observables = _observables(plain.num_qubits)
    cut_circuit = ck.get_locations_and_subcircuits(marked, options=options)
    if backend is not None:
        cut_circuit = ck.transpile_subcircuits(cut_circuit, backend)
    experiment = ck.get_experiment_circuits(cut_circuit, observables)
    results = ck.run_experiments(experiment, backend=_ExactBackend(), shots=1)
    values = ck.estimate_expectation_values(results)
    state = Statevector(plain)
    expected = [state.expectation_value(Pauli(p)).real for p in observables]
    assert np.abs(np.array(values) - expected).max() < EXACT
    return cut_circuit, experiment


@pytest.mark.parametrize("gate", GATES, ids=lambda g: g.name)
def test_local_terms_reproduce_the_gate(gate):
    terms = local_terms(gate)
    # Qubit 0 is the right tensor factor.
    rebuilt = sum(c * np.kron(on_1, on_0) for c, on_0, on_1 in terms)
    target = gate.to_matrix()
    phase = np.vdot(rebuilt.ravel(), target.ravel())
    phase /= abs(phase)
    assert np.abs(rebuilt * phase - target).max() < EXACT
    assert all(c > 0 for c, _, _ in terms)


@pytest.mark.parametrize("gate", GATES, ids=lambda g: g.name)
def test_one_gate_costs_the_optimal_gamma(gate):
    weyl = TwoQubitWeylDecomposition(gate.to_matrix())
    expected = gamma_optimal(u_from_kak(weyl.a, weyl.b, weyl.c))
    assert gamma_hadamard([local_terms(gate)]) == pytest.approx(expected)


@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_cnot_gates_cut_together_cost_two_to_the_k_plus_one_minus_one(count):
    per_cut = [local_terms(CXGate())] * count
    assert gamma_hadamard(per_cut) == pytest.approx(2 ** (count + 1) - 1)
    assert term_count(per_cut) == 4**count


def _side_channel(blocks, between, rho):
    """Run one side's blocks on ``rho`` over (data, ancilla), ancilla starting in 0.

    A measured ancilla is weighted by ``P0 - P1``, which is what its qpd bit amounts to
    once the gate cut's other bit is taken into account. ``between`` holds the local
    unitaries that sit on the data qubit between consecutive cuts.
    """
    zero = np.diag([1, 0]).astype(complex)
    state = np.kron(rho, zero)  # data is qubit 1 of each block, the left factor
    for index, block in enumerate(blocks):
        if index:
            local = np.kron(between[index - 1], np.eye(2))
            state = local @ state @ local.conj().T
        for instruction in block.data:
            if isinstance(instruction.operation, Measure):
                p0, p1 = (np.kron(np.eye(2), p) for p in _PROJECTORS)
                state = p0 @ state @ p0 - p1 @ state @ p1
            else:
                padded = QuantumCircuit(2)
                padded.append(
                    instruction.operation,
                    [block.find_bit(q).index for q in instruction.qubits],
                )
                unitary = Operator(padded).data
                state = unitary @ state @ unitary.conj().T
    return np.einsum("xaya->xy", state.reshape(2, 2, 2, 2))


@pytest.mark.parametrize(
    "gates",
    [
        [CZGate()],
        [UnitaryGate(random_unitary(4, seed=3))],
        [CXGate(), RXXGate(0.9)],
        [CZGate(), UnitaryGate(random_unitary(4, seed=7)), CXGate()],
    ],
    ids=["cz", "su4", "cx-rxx", "three"],
)
def test_the_terms_reconstruct_the_channel(gates):
    """Sum the terms' local channels and compare with the gates and locals between."""
    count = len(gates)
    between_0 = [random_unitary(2, seed=10 + i).data for i in range(count - 1)]
    between_1 = [random_unitary(2, seed=20 + i).data for i in range(count - 1)]
    sides = (
        tuple((cut, 0) for cut in range(count)),
        tuple((cut, 1) for cut in range(count)),
    )
    qpd = hadamard_qpd([local_terms(g) for g in gates], sides)

    unitary = np.eye(4)
    for index, gate in enumerate(gates):
        if index:
            unitary = np.kron(between_1[index - 1], between_0[index - 1]) @ unitary
        unitary = gate.to_matrix() @ unitary

    rng = np.random.default_rng(0)
    for _ in range(3):
        rho = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        total = np.zeros((4, 4), dtype=complex)
        for term in qpd:
            for i in range(2):
                for j in range(2):
                    for k in range(2):
                        for m in range(2):
                            unit_0 = np.zeros((2, 2))
                            unit_0[i, j] = 1
                            unit_1 = np.zeros((2, 2))
                            unit_1[k, m] = 1
                            weight = rho[2 * k + i, 2 * m + j]
                            if weight == 0:
                                continue
                            total += (
                                term["c"]
                                * weight
                                * np.kron(
                                    _side_channel(term["op_1"], between_1, unit_1),
                                    _side_channel(term["op_0"], between_0, unit_0),
                                )
                            )
        assert np.abs(total - unitary @ rho @ unitary.conj().T).max() < EXACT
    assert sum(abs(term["c"]) for term in qpd) == pytest.approx(
        gamma_hadamard([local_terms(g) for g in gates])
    )


@pytest.mark.parametrize(
    ("cuts", "gamma", "groups"),
    [
        ([UnitaryGate(random_unitary(4, seed=5))], 5.627668254, 16),
        ([CZGate(), CZGate()], 7.0, 16),
        ([CXGate(), RXXGate(0.9)], 6.133307639, 16),
        ([CZGate(), CXGate(), CZGate()], 15.0, 64),
    ],
    ids=["su4", "two-cz", "cx-rxx", "three"],
)
def test_auto_uses_ancillas_where_they_cost_less(cuts, gamma, groups):
    options = CutOptions(consolidate="never")
    cut_circuit, experiment = _check_exact(
        _two_pieces(cuts), _two_pieces(cuts, cut=False), options
    )
    assert [s.num_qubits for s in cut_circuit.subcircuits] == [3, 3]
    assert experiment.gamma == pytest.approx(gamma)
    assert experiment.num_groups == groups


@pytest.mark.parametrize(
    "cuts",
    [[CZGate()], [SwapGate()], [(CZGate(), (0, 2)), (CZGate(), (1, 3))]],
    ids=["cz", "swap", "parallel-cz"],
)
def test_auto_leaves_cuts_alone_where_ancillas_save_nothing(cuts):
    """Without ancillas these are already optimal, so the extra qubits buy nothing."""
    plain = _two_pieces(cuts, cut=False, between=False)
    cut_circuit, _ = _check_exact(
        _two_pieces(cuts, between=False), plain, CutOptions(consolidate="never")
    )
    assert [s.num_qubits for s in cut_circuit.subcircuits] == [2, 2]
    assert not locate_ancillas(cut_circuit.subcircuits)


@pytest.mark.parametrize("cuts", [[CZGate()], [SwapGate()]], ids=["cz", "swap"])
def test_forcing_ancillas_keeps_the_gamma_with_fewer_terms(cuts):
    options = CutOptions(ancilla_gate_cuts=True, consolidate="never")
    _, forced = _check_exact(_two_pieces(cuts), _two_pieces(cuts, cut=False), options)
    _, plain = _check_exact(
        _two_pieces(cuts),
        _two_pieces(cuts, cut=False),
        CutOptions(ancilla_gate_cuts=False, consolidate="never"),
    )
    assert forced.gamma == pytest.approx(plain.gamma)
    assert forced.num_groups < plain.num_groups


def test_turning_ancillas_off_restores_the_separate_cuts():
    options = CutOptions(ancilla_gate_cuts=False, consolidate="never")
    cuts = [CZGate(), CZGate()]
    cut_circuit, experiment = _check_exact(
        _two_pieces(cuts), _two_pieces(cuts, cut=False), options
    )
    assert [s.num_qubits for s in cut_circuit.subcircuits] == [2, 2]
    assert experiment.gamma == pytest.approx(9)


def test_each_pair_of_pieces_gets_its_own_ancillas():
    cut_circuit, experiment = _check_exact(_chain(), _chain(cut=False))
    assert [s.num_qubits for s in cut_circuit.subcircuits] == [3, 4, 3]
    assert experiment.gamma == pytest.approx(49)
    assert experiment.num_groups == 256


def test_ancillas_route_next_to_their_qubits():
    backend = GenericBackendV2(
        num_qubits=6,
        basis_gates=["cz", "rz", "sx", "x"],
        coupling_map=CouplingMap.from_line(6),
        seed=3,
    )
    cuts = [CZGate(), UnitaryGate(random_unitary(4, seed=7))]
    cut_circuit, experiment = _check_exact(
        _two_pieces(cuts), _two_pieces(cuts, cut=False), backend=backend
    )
    edges = {frozenset(edge) for edge in backend.coupling_map.get_edges()}
    placeholders = locate_placeholders(cut_circuit.subcircuits)
    ancillas = locate_ancillas(cut_circuit.subcircuits)
    assert len(ancillas) == 4
    for (cut, sub), ancilla in ancillas.items():
        data = next(
            placeholders[(cut, side)]
            for side in (0, 1)
            if placeholders[(cut, side)].subcircuit == sub
        )
        assert frozenset((ancilla.qubit, data.qubit)) in edges
    for group in experiment.experiments:
        for setting in group:
            for circuit in setting.values():
                assert set(circuit.count_ops()) <= {"cz", "rz", "sx", "x", "measure"}


class _Uncoupled:
    """A backend coupling only qubits 0 and 1, which no ancilla here is next to."""

    coupling_map = CouplingMap([[0, 1]])


def _with_ancillas(options):
    cuts = [CZGate(), CZGate()]
    return ck.get_locations_and_subcircuits(_two_pieces(cuts), options=options)


def test_an_unroutable_group_falls_back_to_cuts_without_ancillas():
    cut_circuit = _with_ancillas(CutOptions(consolidate="never"))
    assert locate_ancillas(cut_circuit.subcircuits)

    kept = _check_ancillas(cut_circuit.subcircuits, _Uncoupled(), cut_circuit.options)
    assert not locate_ancillas(kept)

    fallback = cut_circuit._replace(subcircuits=kept)
    experiment = ck.get_experiment_circuits(fallback, ["ZZZZ"])
    assert experiment.gamma == pytest.approx(9)


def test_an_unroutable_group_raises_when_ancillas_are_forced():
    cut_circuit = _with_ancillas(
        CutOptions(ancilla_gate_cuts=True, consolidate="never")
    )
    with pytest.raises(QCutError, match="did not end up next to"):
        _check_ancillas(cut_circuit.subcircuits, _Uncoupled(), cut_circuit.options)


@pytest.mark.parametrize("backend_name", ["IQMFakeAdonis", "IQMFakeDeneb"])
@pytest.mark.parametrize(
    ("cuts", "between"),
    [
        ([CZGate(), CZGate()], True),
        ([CXGate(), RXXGate(0.7)], False),
        ([UnitaryGate(random_unitary(4, seed=7)), CZGate()], True),
    ],
    ids=["two-cz", "back-to-back", "su4-cz"],
)
def test_iqm_routing_keeps_the_ancillas(backend_name, cuts, between):
    """IQM's transpiler routes each ancilla to its qubit, through a resonator too."""
    iqm = pytest.importorskip(
        "iqm.qiskit_iqm", reason='needs the IQM adapter: pip install "QCut[iqm]"'
    )
    backend = getattr(iqm, backend_name)()
    options = CutOptions(ancilla_gate_cuts=True, consolidate="never")
    cut_circuit, experiment = _check_exact(
        _two_pieces(cuts, between=between),
        _two_pieces(cuts, cut=False, between=between),
        options,
        backend,
    )
    names = {i.operation.name for s in cut_circuit.subcircuits for i in s.data}
    assert {"HTCZ_0", "HTCZ_1"} <= names
    assert experiment.num_groups == term_count([local_terms(g) for g in cuts])


_MOVE = Gate("move", 2, [])


def _fenced(between) -> QuantumCircuit:
    """Ancilla 0 and qubit 1 fenced as routing leaves them, ``between`` the fences.

    Qubit 2 is a resonator and qubit 3 another qubit.
    """
    circuit = QuantumCircuit(4)
    circuit.append(NonCommutingGate("HTA_0"), [0])
    circuit.append(NonCommutingGate("HTD_0"), [1])
    for operation, qubits in between:
        circuit.append(operation, qubits)
    circuit.append(NonCommutingGate("HT_0"), [0])
    circuit.append(NonCommutingGate("cutCZ_c_0"), [1])
    return circuit


@pytest.mark.parametrize(
    ("between", "at"),
    [
        ([(CZGate(), [0, 1])], 2),
        ([(_MOVE, [1, 2]), (CZGate(), [0, 2]), (_MOVE, [1, 2])], 3),
        ([(_MOVE, [0, 2]), (CZGate(), [1, 2]), (_MOVE, [0, 2])], 3),
    ],
    ids=["direct", "data-moved", "ancilla-moved"],
)
def test_a_routed_stand_in_is_found(between, at):
    claimed = claim_stand_ins(_fenced(between))
    assert claimed.data[at].operation.name == "HTCZ_0"


@pytest.mark.parametrize(
    "between",
    [
        [(CZGate(), [0, 1]), (CZGate(), [1, 3])],
        [(_MOVE, [1, 2]), (CZGate(), [0, 2]), (CZGate(), [3, 2]), (_MOVE, [1, 2])],
        [(CZGate(), [0, 3])],
    ],
    ids=["another-gate", "resonator-shared", "wrong-pair"],
)
def test_an_unclear_stand_in_is_not_guessed(between):
    assert claim_stand_ins(_fenced(between)) is None


def test_the_qubit_budget_is_respected():
    marked = _two_pieces([CZGate(), CZGate()])
    auto = ck.get_locations_and_subcircuits(
        marked, max_qubits=[2, 2], options=CutOptions(consolidate="never")
    )
    assert [s.num_qubits for s in auto.subcircuits] == [2, 2]

    with pytest.raises(QCutError, match="too wide"):
        ck.get_locations_and_subcircuits(
            marked,
            max_qubits=[2, 2],
            options=CutOptions(ancilla_gate_cuts=True, consolidate="never"),
        )


def test_sampling_draws_over_the_ancilla_decomposition():
    options = CutOptions(
        consolidate="never", expansion="sample", num_samples=50, seed=3
    )
    cuts = [CZGate(), CZGate()]
    cut_circuit = ck.get_locations_and_subcircuits(_two_pieces(cuts), options=options)
    experiment = ck.get_experiment_circuits(cut_circuit, ["ZZZZ"])
    assert experiment.sampled
    assert np.abs(experiment.coefficients).sum() == pytest.approx(7)


def test_drawn_terms_follow_the_listed_decomposition():
    gates = [CXGate(), RXXGate(0.9), UnitaryGate(random_unitary(4, seed=5))]
    per_cut = [local_terms(g) for g in gates]
    sides = (((0, 0), (1, 0), (2, 0)), ((0, 1), (1, 1), (2, 1)))
    listed = hadamard_qpd(per_cut, sides)
    indices = list(itertools.product(*(range(len(t)) for t in per_cut)))
    keys = [(i, i, None) for i in indices] + [
        (i, j, g) for i, j in itertools.combinations(indices, 2) for g in (0, 1)
    ]
    cache: dict = {}
    for key, term in zip(keys, listed, strict=True):
        built = hadamard_term(per_cut, sides, key, cache)
        assert built["c"] == pytest.approx(term["c"], abs=EXACT)
        assert built["op_0"] == term["op_0"] and built["op_1"] == term["op_1"]

    draws = 200_000
    counts = Counter(sample_hadamard_terms(per_cut, draws, np.random.default_rng(1)))
    assert set(counts) <= set(keys)
    p = np.array([abs(term["c"]) for term in listed]) / gamma_hadamard(per_cut)
    seen = np.array([counts[key] for key in keys]) / draws
    assert np.all(np.abs(seen - p) < 5 * np.sqrt(p * (1 - p) / draws) + 1e-12)


def test_a_group_too_large_to_list_is_sampled(monkeypatch):
    def refuse(*_args):
        raise AssertionError("listed every term of an ancilla group")

    monkeypatch.setattr("QCut.qpd.qpd_operations.hadamard_qpd", refuse)
    options = CutOptions(consolidate="never", num_samples=200, seed=4)
    cuts = [CZGate()] * 8
    cut_circuit = ck.get_locations_and_subcircuits(_two_pieces(cuts), options=options)
    experiment = ck.get_experiment_circuits(cut_circuit, ["ZZZZ"])
    assert experiment.sampled
    # All eight in one group: 2^9 - 1, where a group of four and four CZs alone would
    # cost (2^5 - 1) * 3^4.
    assert np.abs(experiment.coefficients).sum() == pytest.approx(2**9 - 1)


def test_unknown_strategy_is_rejected():
    with pytest.raises(QCutError, match="ancilla_gate_cuts"):
        CutOptions(ancilla_gate_cuts="always")
