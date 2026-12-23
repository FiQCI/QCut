"""CZ stand-ins that make IQM's transpiler route each ancilla to its cut's qubit.

A cut's block on ``(ancilla, data)`` is at most one CZ between single-qubit gates. IQM's
transpiler takes no placeholder spanning two qubits, so without help it leaves the pair
wherever the layout put it. A real CZ, fenced by a marker on both qubits before it and
by the cut's own markers after it, is routed like any other gate: directly on a device
that couples the pair, and between two MOVEs through the resonator on one that does not.
Found again after routing, it becomes a :class:`StandIn`, which each experiment replaces
by its block's CZ or removes, with the block's single-qubit gates at the markers.
"""

from __future__ import annotations

from qiskit import QuantumCircuit
from qiskit.circuit import Barrier, CircuitInstruction, Instruction
from qiskit.circuit.library import CZGate

from QCut.qpd.bundle import (
    ANCILLA_PREFIX,
    STAND_IN,
    STAND_IN_ANCILLA,
    STAND_IN_DATA,
    locate_ancillas,
    locate_placeholders,
    parse_placeholder,
)


class StandIn(Instruction):
    """Where a cut's block puts its CZ, if the block has one."""

    def __init__(self, name: str):
        super().__init__(name=name, num_qubits=2, num_clbits=0, params=[])


def fence_names(subcircuits: list[QuantumCircuit]) -> set[str]:
    """The names of the markers :func:`add_stand_ins` puts in ``subcircuits``."""
    return {
        f"{prefix}{cut}"
        for cut, _ in locate_ancillas(subcircuits)
        for prefix in (STAND_IN_ANCILLA, STAND_IN_DATA)
    }


def add_stand_ins(subcircuit: QuantumCircuit, marked: QuantumCircuit) -> QuantumCircuit:
    """Put a fenced CZ on each ancilla and its cut's qubit, before the cut's markers.

    Args:
        subcircuit: the subcircuit with its placeholders.
        marked: the same subcircuit with its placeholders turned into barriers.
    """
    ancillas = locate_ancillas([subcircuit])
    if not ancillas:
        return marked
    data = {cut: found for (cut, _), found in locate_placeholders([subcircuit]).items()}
    out = marked.copy()
    for (cut, _), ancilla in sorted(ancillas.items(), key=lambda item: -item[1].index):
        on_ancilla, on_data = out.qubits[ancilla.qubit], out.qubits[data[cut].qubit]
        fence_ancilla = Barrier(1, label=f"{STAND_IN_ANCILLA}{cut}")
        fence_data = Barrier(1, label=f"{STAND_IN_DATA}{cut}")
        added = (
            CircuitInstruction(fence_ancilla, (on_ancilla,)),
            CircuitInstruction(fence_data, (on_data,)),
            CircuitInstruction(CZGate(), (on_ancilla, on_data)),
        )
        for instruction in reversed(added):
            out._data.insert(ancilla.index, instruction)
    return out


def _between(data, wire, start: int, stop: int) -> list[int]:
    """Indices of the instructions on ``wire`` between ``start`` and ``stop``."""
    return [index for index in range(start + 1, stop) if wire in data[index].qubits]


def _is(instruction, name: str, qubits: set) -> bool:
    return instruction.operation.name == name and set(instruction.qubits) == qubits


def _routed(data, ancilla_at, ancilla_end, data_at, data_end) -> int | None:
    """Where the stand-in between these markers went, or None if it is not clear.

    Between its fences it is either one CZ on the pair, or, through a resonator, one
    of the pair moved in, a CZ between the other and the resonator, and moved back.
    Anything else could be a gate of the circuit's own, so it is not guessed at.
    """
    ancilla, qubit = data[ancilla_at].qubits[0], data[data_at].qubits[0]
    on_ancilla = _between(data, ancilla, ancilla_at, ancilla_end)
    on_qubit = _between(data, qubit, data_at, data_end)
    if len(on_ancilla) == 1 and on_ancilla == on_qubit:
        (cz,) = on_ancilla
        return cz if _is(data[cz], "cz", {ancilla, qubit}) else None

    for parked, other, moves, single in (
        (ancilla, qubit, on_ancilla, on_qubit),
        (qubit, ancilla, on_qubit, on_ancilla),
    ):
        if len(moves) != 2 or len(single) != 1:
            continue
        (cz,), (first, last) = single, moves
        resonators = set(data[first].qubits) - {parked}
        if len(resonators) != 1 or not first < cz < last:
            continue
        (resonator,) = resonators
        pair = {parked, resonator}
        if (
            _is(data[first], "move", pair)
            and _is(data[last], "move", pair)
            and _is(data[cz], "cz", {other, resonator})
            and _between(data, resonator, first, last) == [cz]
        ):
            return cz
    return None


def claim_stand_ins(circuit: QuantumCircuit) -> QuantumCircuit | None:
    """Turn each routed stand-in into a :class:`StandIn`, in place.

    Returns:
        The circuit, or None if any stand-in cannot be told from the circuit's own
        gates, in which case the circuit is not changed.
    """
    data = circuit.data
    where = {op.operation.name: index for index, op in enumerate(data)}
    placeholder_of = {
        parsed[0]: name for name in where if (parsed := parse_placeholder(name))
    }
    found = {}
    for name in where:
        if not name.startswith(STAND_IN_ANCILLA):
            continue
        cut = int(name[len(STAND_IN_ANCILLA) :])
        index = _routed(
            data,
            where[name],
            where[f"{ANCILLA_PREFIX}{cut}"],
            where[f"{STAND_IN_DATA}{cut}"],
            where[placeholder_of[cut]],
        )
        if index is None:
            return None
        found[index] = cut
    for index, cut in found.items():
        stand_in = StandIn(f"{STAND_IN}{cut}")
        data[index] = CircuitInstruction(stand_in, data[index].qubits)
    return circuit


def stand_in_cuts(subcircuits: list[QuantumCircuit]) -> set[tuple[int, int]]:
    """``(cut, subcircuit)`` for every :class:`StandIn` in ``subcircuits``."""
    return {
        (int(instruction.operation.name[len(STAND_IN) :]), sub)
        for sub, subcircuit in enumerate(subcircuits)
        for instruction in subcircuit.data
        if instruction.operation.name.startswith(STAND_IN)
    }
