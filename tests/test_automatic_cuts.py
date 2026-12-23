"""Tests for CircuitKnitting package."""  # noqa: N999

import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit_aer import AerSimulator

import QCut as ck

# import QCut as ck
import tests.solutions_automatic_cuts as sq
from QCut import CutOptions, find_cuts
from QCut.errors.qcuterror import QCutError
from QCut.execution.run import run_cut_circuit
from QCut.QCutFind.combine_subcircuits import construct_final_subcircuits
from QCut.utils.circuit import circuit_fingerprint

#: Bound on each expectation value. The failure this guards against, a cut circuit that
#: does not reconstruct its original, misses by order one, so a bound seven times
#: tighter than that is plenty. Set alongside SHOTS to keep a factor of 2.5 over the
#: worst error measured across four passes, which is 0.060.
TOLERANCE = 0.15

#: Shot budget per fixture. The version matrix runs these cases in every environment and
#: they are the only end-to-end path it still covers, so the budget is the smallest one
#: that keeps the tolerance comfortable rather than the largest one affordable.
SHOTS = 2**11

#: One simulator for the whole module. Building an AerSimulator per test costs several
#: seconds of thread-pool setup, which is most of what the parametrised cases would
#: otherwise spend.
SIMULATOR = AerSimulator()

mult = 1.635

circuit1 = QuantumCircuit(4)
circuit1.r(mult * 0.46262, mult * 0.1446, 0)
circuit1.cx(0, 1)
circuit1.cx(1, 2)
circuit1.cx(2, 3)

circuit2 = QuantumCircuit(4)
circuit2.r(mult * 0.46262, mult * 0.1446, 0)
circuit2.cx(0, 1)

circuit2.cx(1, 2)
circuit2.cx(1, 2)
circuit2.cx(1, 2)

circuit2.cx(2, 3)


def test_find_cuts() -> None:
    """Test find_cuts function.

    This function tests whether the find_cuts method correctly identifies the cut
    locations in the provided test circuits by comparing the result to the
    pre-defined solutions.
    """
    for solution_index, circ in enumerate(sq.test_circuits):
        options = CutOptions(
            finder_num_partitions=sq.cut_sizes[solution_index],
            finder_cut_mode="both",
        )

        cut_circuit = find_cuts(circ.copy(), options=options)

        assert len(cut_circuit.subcircuits) == sq.cut_sizes[solution_index]


def test_find_gate_cuts():
    """Test find_cuts function on a circuit with a cut gate.

    This function tests whether the find_cuts method correctly identifies the cut
    locations in a circuit containing a cut gate by comparing the result to the
    expected number of subcircuits.
    """
    options = CutOptions(
        finder_num_partitions=2,
        finder_cut_mode="both",
    )
    cut_circuit = find_cuts(circuit1.copy(), options=options)

    assert len(cut_circuit.subcircuits) == 2

    print(cut_circuit.subcircuits[0])
    print(cut_circuit.subcircuits[1])

    for circ in cut_circuit.subcircuits:
        for op in circ.data:
            assert "meas" not in op.operation.name.lower()
            assert "init" not in op.operation.name.lower()


def test_auto_refine_wire():
    """Test find_cuts function on a circuit with a cut gate.

    This function tests whether the find_cuts method correctly identifies the cut
    locations in a circuit containing a cut gate by comparing the result to the
    expected number of subcircuits.
    """
    options = CutOptions(
        finder_num_partitions=2,
        finder_max_qubits=[2, 2],
        finder_cut_mode="wire",
    )
    cut_circuit = find_cuts(circuit2.copy(), options=options)

    assert len(cut_circuit.subcircuits) == 2


def test_auto_refine_gate():
    """Test find_cuts function on a circuit with a cut gate.

    This function tests whether the find_cuts method correctly identifies the cut
    locations in a circuit containing a cut gate by comparing the result to the
    expected number of subcircuits.
    """
    options = CutOptions(
        finder_num_partitions=2,
        finder_max_qubits=[2, 2],
        finder_cut_mode="gate",
    )
    cut_circuit = find_cuts(circuit2.copy(), options=options)

    assert len(cut_circuit.subcircuits) == 2

    for circ in cut_circuit.subcircuits:
        for op in circ.data:
            assert "meas" not in op.operation.name.lower()
            assert "init" not in op.operation.name.lower()


def test_construct_final_subcircuits():
    """Test the construction of final subcircuits.

    This function tests whether the final subcircuits are correctly constructed
    after identifying cut locations by comparing the operations in the generated
    subcircuits to the expected operations.
    """
    options = CutOptions(
        finder_num_partitions=2,
        finder_max_qubits=[2, 2],
        finder_cut_mode="gate",
    )
    cut_circuit = find_cuts(circuit2.copy(), options=options)

    final_circs = construct_final_subcircuits(
        cut_circuit.subcircuits, [circuit2.num_qubits]
    )

    assert len(final_circs) == 1


def test_a_piece_that_fits_no_budget_is_kept():
    """Pieces of 5, 4 and 1 qubits cannot all go into two of 4, and none may be lost."""
    pieces = [QuantumCircuit(width) for width in (1, 5, 4)]
    final = construct_final_subcircuits(pieces, [4, 4])
    assert sorted(piece.num_qubits for piece in final) == [1, 4, 5]


@pytest.mark.parametrize("index", range(len(sq.test_circuits)))
@pytest.mark.sim
def test_expectation_values(index: int) -> None:
    """Find the cuts, run the pieces, and check the expectation values come back.

    One case per fixture rather than one loop over all of them, so that a failure names
    the circuit that failed and the expensive fixtures can be marked without taking the
    cheap ones with them. This is the only end-to-end path the qiskit version matrix
    still runs, which is deliberate: it is the one that would notice a transpiler or
    primitive change breaking the pipeline while every unit test stayed green.
    """
    options = CutOptions(
        finder_num_partitions=sq.cut_sizes[index],
        finder_cut_mode="both",
    )
    cut_circuit = find_cuts(sq.test_circuits[index].copy(), options=options)
    values = run_cut_circuit(
        cut_circuit, sq.test_observables[index], SIMULATOR, shots=SHOTS
    )
    for expected, actual in zip(sq.exp_val_solutions[index], values):
        assert abs(expected - actual) <= TOLERANCE, (  # noqa: S101
            f"fixture {index}: expected {expected}, got {actual}"
        )


def _finder_circuit():
    """Dense enough that the partitioner has real choices to make."""
    import numpy as np

    rng = np.random.default_rng(11)
    circuit = QuantumCircuit(10)
    for qubit in range(10):
        circuit.h(qubit)
    for _ in range(2):
        for first in range(9):
            circuit.rzz(float(rng.uniform(0.2, 1.2)), first, first + 1)
        for first in range(0, 8, 2):
            circuit.rzz(float(rng.uniform(0.2, 1.2)), first, first + 2)
    return circuit


def _cost(options):
    from QCut.qpd.qpd_operations import plan_cost

    options = options.replace(
        finder_max_qubits=[5, 5],
        finder_cut_mode="both",
    )

    found = ck.find_cuts(_finder_circuit().copy(), options=options)
    return plan_cost(found, options)


def test_the_finder_is_deterministic():
    """Two runs on one circuit must agree.

    METIS used to be seeded from ``np.random.randint``, so repeated runs returned
    partitions whose overheads differed by up to three orders of magnitude with no way
    to reproduce the good one.
    """
    options = CutOptions()
    assert _cost(options) == _cost(options)


def test_the_seed_moves_the_candidate_set():
    """``seed`` shifts which partitions are tried, and each choice is reproducible."""
    first = CutOptions(seed=0)
    second = CutOptions(seed=500)
    assert _cost(first) == _cost(first)
    assert _cost(second) == _cost(second)


def test_more_candidates_never_cost_more():
    """The candidates are consecutive seeds, so a larger set contains the smaller one.

    Costing whole plans and keeping the cheapest therefore cannot get worse by looking
    at more of them, which is what makes the knob safe to raise.
    """
    few = _cost(CutOptions(seed=0, finder_candidates=1))
    many = _cost(CutOptions(seed=0, finder_candidates=6))
    assert many <= few + 1e-9


def test_a_single_candidate_still_works():
    """``finder_candidates=1`` is the old cost, with the determinism kept."""
    assert _cost(CutOptions(finder_candidates=1)) > 0


@pytest.mark.parametrize("value", [0, True, 2.5, "many"])
def test_finder_candidates_must_be_auto_or_positive(value):
    with pytest.raises(QCutError, match="finder_candidates"):
        CutOptions(finder_candidates=value)


def test_auto_candidates_never_cost_more_than_the_fewest_it_tries():
    """``"auto"`` costs at least the first 20, so it is never worse than 20."""
    assert _cost(CutOptions(seed=0)) <= _cost(CutOptions(seed=0, finder_candidates=20))


def test_auto_candidates_stop_once_new_partitions_stop_paying(monkeypatch):
    """After the fewest, ``"auto"`` stops at its patience of new partitions in a row
    that are no cheaper. Repeats do not count, so it has to see new ones."""
    import QCut.QCutFind.cut_finding as cut_finding
    import QCut.qpd.qpd_operations as qpd_operations

    monkeypatch.setattr(cut_finding, "MIN_AUTO_CANDIDATES", 2)
    monkeypatch.setattr(cut_finding, "AUTO_CANDIDATE_PATIENCE", 3)
    splits, first_costed = [], []
    real = cut_finding.get_locations_and_subcircuits

    def recorded(circuit, **kwargs):
        splits.append(1)
        return real(circuit, **kwargs)

    def flat(*_args, **_kwargs):
        first_costed.append(len(splits))
        return 1.0  # nothing after the first plan is cheaper

    monkeypatch.setattr(cut_finding, "get_locations_and_subcircuits", recorded)
    monkeypatch.setattr(qpd_operations, "plan_cost", flat)
    ck.find_cuts(
        _clusters(6, 3, 8),  # many different partitions to try
        options=CutOptions(finder_max_qubits=7, consolidate="never"),
    )
    assert len(splits) == first_costed[0] + 3


def _widths(found):
    return sorted(sub.num_qubits for sub in found.subcircuits)


def test_a_qubit_budget_is_met_by_the_partitioner():
    """The budget has to be asked for, not repaired for.

    The graph's nodes are wire segments, so balancing node counts says nothing about how
    many qubits a partition holds. Weighting the nodes per qubit and naming each
    partition's share gets the constraint met while the cut is chosen. Repairing it
    afterwards, by moving whole qubits across and paying in cuts, used to cost up to
    three orders of magnitude in sampling overhead on exactly these circuits.
    """
    from QCut.qpd.qpd_operations import plan_cost

    options = CutOptions(
        consolidate="never",
        joint_rotation_cuts=False,
        wire_cut_communication="never",
        finder_max_qubits=[5, 5],
        finder_cut_mode="both",
    )
    found = ck.find_cuts(_finder_circuit().copy(), options=options)
    assert _widths(found) == [5, 5]
    # The optimum over balanced bipartitions of this circuit, found by exhaustion.
    assert plan_cost(found, options) < 30.0


def test_an_uneven_budget_is_respected():
    """Shares come from ``max_qubits``, so they do not have to be equal."""
    found = ck.find_cuts(
        _finder_circuit().copy(),
        options=CutOptions(finder_cut_mode="both", finder_max_qubits=[7, 3]),
    )
    assert max(_widths(found)) <= 7


@pytest.mark.parametrize("consolidate", ["auto", "never"])
def test_a_budget_too_small_for_the_circuit_raises(consolidate):
    """Ten qubits cannot fit in two pieces of four, so no piece may come back wider."""
    with pytest.raises(QCutError, match="qubit budget"):
        ck.find_cuts(
            _finder_circuit().copy(),
            options=CutOptions(finder_max_qubits=4, consolidate=consolidate),
        )


def _rzz_ring(angle) -> QuantumCircuit:
    circuit = QuantumCircuit(6)
    circuit.h(range(6))
    for first, second in [(0, 1), (1, 2), (3, 4), (4, 5), (2, 3), (1, 4)]:
        circuit.rzz(angle, first, second)
    return circuit


@pytest.mark.parametrize("cut_mode", ["both", "wire"])
@pytest.mark.parametrize("consolidate", ["auto", "never"])
def test_an_unbound_two_qubit_gate_raises_a_clear_error(consolidate, cut_mode):
    """Costing a cut needs the gate's matrix, which an unbound gate does not have."""
    options = CutOptions(
        finder_max_qubits=4, consolidate=consolidate, finder_cut_mode=cut_mode
    )
    with pytest.raises(QCutError, match="rzz gates have unbound parameters"):
        ck.find_cuts(_rzz_ring(Parameter("t")), options=options)


def test_unbound_single_qubit_gates_can_be_cut_around():
    """Only multi-qubit gates need their parameters bound to be costed."""
    circuit = _rzz_ring(0.4)
    circuit.ry(Parameter("t"), range(6))
    found = ck.find_cuts(circuit, options=CutOptions(finder_max_qubits=4))
    assert found.cut_locations


def test_candidates_with_the_same_cuts_are_split_once(monkeypatch):
    """Seeds often settle on the same cuts, and splitting a repeat finds nothing new."""
    import QCut.QCutFind.cut_finding as cut_finding

    marked = []
    real = cut_finding.get_locations_and_subcircuits

    def recorded(circuit, **kwargs):
        marked.append(circuit)
        return real(circuit, **kwargs)

    monkeypatch.setattr(cut_finding, "get_locations_and_subcircuits", recorded)
    options = CutOptions(finder_max_qubits=6, consolidate="never", finder_candidates=20)
    ck.find_cuts(_finder_circuit(), options=options)
    assert 1 < len(marked) < options.finder_candidates
    assert len({circuit_fingerprint(circuit) for circuit in marked}) == len(marked)


def _clusters(size: int, bridges: int, seed: int) -> QuantumCircuit:
    """Two chains of ``size`` qubits joined by a few CX gates at different times."""
    import random

    rng = random.Random(seed)
    circuit = QuantumCircuit(2 * size)
    circuit.h(range(2 * size))
    for step in range(4):
        for half in (0, size):
            for qubit in range(size - 1):
                circuit.cx(half + qubit, half + qubit + 1)
            circuit.ry(0.3 + 0.1 * step, range(2 * size))
        for _ in range(bridges):
            circuit.cx(rng.randrange(size), size + rng.randrange(size))
    return circuit


def _ancillas(cut_circuit) -> int:
    from QCut.pre_process.circuit_preparation import ANCILLA_REGISTER

    return sum(
        register.size
        for subcircuit in cut_circuit.subcircuits
        for register in subcircuit.qregs
        if register.name.startswith(ANCILLA_REGISTER)
    )


@pytest.mark.parametrize(
    ("circuit", "budget"),
    [(_rzz_ring(0.4), 4), (_clusters(5, 2, seed=2), 6)],
    ids=["ring", "clusters"],
)
def test_forced_ancillas_get_a_partition_with_room_for_them(circuit, budget):
    """A candidate without room is skipped, and the partitioner is asked for room.

    The ring needs the first: its first candidates leave no room. The clusters need
    the second: no candidate the whole budget is asked for leaves room.
    """
    options = CutOptions(finder_max_qubits=budget, ancilla_gate_cuts=True)
    found = ck.find_cuts(circuit, options=options)
    assert max(subcircuit.num_qubits for subcircuit in found.subcircuits) <= budget
    assert _ancillas(found) == 2  # noqa: PLR2004


def test_forced_ancillas_that_never_fit_say_so():
    options = CutOptions(finder_max_qubits=3, ancilla_gate_cuts=True)
    with pytest.raises(QCutError, match="ancillas included"):
        ck.find_cuts(_rzz_ring(0.4), options=options)


def test_no_budget_leaves_the_split_free_to_be_uneven():
    """Without a budget an unbalanced split is often much cheaper, so do not force one.

    Balancing unconditionally would make the unconstrained path worse, which is why the
    node weights are only applied when there is a budget to meet.
    """
    from QCut.qpd.qpd_operations import plan_cost

    options = CutOptions(
        finder_num_partitions=2,
        finder_cut_mode="both",
        consolidate="never",
        joint_rotation_cuts=False,
        wire_cut_communication="never",
    )
    free = ck.find_cuts(_finder_circuit().copy(), options=options)

    options = options.replace(finder_max_qubits=[5, 5])

    budgeted = ck.find_cuts(_finder_circuit().copy(), options=options)
    assert plan_cost(free, options) <= plan_cost(budgeted, options) + 1e-9


def _segments_are_distinct(circuit: QuantumCircuit) -> None:
    """Every gate puts one new node on each of its qubits, shared with no other."""
    from QCut.QCutFind.graph_circuit_utils import circ_to_graph

    _, nodes_on_qubit = circ_to_graph(circuit)
    nodes = [node for segment in nodes_on_qubit.values() for node in segment]
    assert len(nodes) == len(set(nodes)) == 2 * circuit.size()


def test_graph_nodes_are_not_reused_after_a_fresh_pair_of_qubits():
    """A gate on two unseen qubits used to lower the next free node id."""
    circuit = QuantumCircuit(11)
    circuit.cx(0, 1)
    circuit.cx(1, 9)
    circuit.cx(2, 3)
    for _ in range(3):
        circuit.cx(0, 1)
    _segments_are_distinct(circuit)


def test_graph_builds_when_only_high_qubits_interact():
    """The graph used to be sized from operation positions, not from its node ids."""
    circuit = QuantumCircuit(10)
    circuit.cx(8, 9)
    circuit.cx(8, 9)
    _segments_are_distinct(circuit)


def _chain_with_idle_qubits() -> QuantumCircuit:
    """A chain on qubits 0-3, with 4 and 5 left out of it."""
    circuit = QuantumCircuit(6)
    circuit.h(0)
    for qubit in range(3):
        circuit.cx(qubit, qubit + 1)
    circuit.x(5)
    return circuit


def test_qubits_no_cut_separates_join_a_cut_part():
    """They used to come back as one-qubit subcircuits of their own."""
    cut_circuit = find_cuts(_chain_with_idle_qubits(), options=CutOptions(seed=1))
    assert sorted(cut_circuit.num_qubits) == [3, 3]


def test_joining_a_part_adds_no_empty_register():
    """IQM refuses a job with a register nothing writes to, which one of no bits is.

    The uncut qubit joins the prepare side of the wire cut, which measures nothing into
    the qpd register.
    """
    circuit = QuantumCircuit(5)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.cx(1, 2)
    circuit.append(ck.cut(), [2])
    circuit.cx(2, 3)
    circuit.x(4)
    cut_circuit = ck.get_locations_and_subcircuits(circuit)
    assert sorted(cut_circuit.num_qubits) == [3, 3]
    for subcircuit in cut_circuit.subcircuits:
        assert all(register.size for register in subcircuit.cregs)


def test_idle_qubits_do_not_make_a_cut_that_separates_nothing_valid():
    """The idle qubits used to count as the parts the cut produced."""
    circuit = _chain_with_idle_qubits()
    circuit.append(ck.cutCZ(), [0, 1])  # the cx before it still joins 0 and 1
    with pytest.raises(QCutError, match="Invalid cuts"):
        ck.get_locations_and_subcircuits(circuit)
