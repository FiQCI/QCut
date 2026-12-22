[![Current Release](https://img.shields.io/github/v/release/JooNiv/QCut?cacheSeconds=1)](https://github.com/JooNiv/QCut/releases)
[![Coverage Status](https://img.shields.io/coverallsCoverage/github/JooNiv/QCut?cacheSeconds=0)](https://coveralls.io/github/JooNiv/QCut?branch=main)
![Python](https://img.shields.io/badge/python-3.11_|_3.12-blue)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/qcut?period=total&units=INTERNATIONAL_SYSTEM&left_color=GREY&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/qcut)
[![License](https://img.shields.io/badge/license-Apache_2.0-orange)](https://opensource.org/licenses/Apache-2.0)

# QCut

<img src="docs/_static/images/diagram/qcut-diagram-left-logo.png" alt="QCut Diagram" width="1000">

QCut is a quantum circuit knitting package built on top of qiskit for performing gate cuts and resetless wire cuts allowing simulation of larger quantum circuits on smaller quantum devices or simulators at the cost of a circuit overhead. QCut has been designed and tested to work with IQM's qpus, and the Finnish Quantum Computing Infrastructure ([FiQCI](https://fiqci.fi/)).

QCut has been built at CSC - IT Center for Science (Finnish IT Center for Science).

See the [documentation](https://fiqci.fi/QCut/) for the full usage guide, every option, examples and the theory behind the decompositions.

# Installation

A UNIX-like system is needed, since [PyMetis](https://github.com/inducer/pymetis) is used for automatic cut finding. On Windows use WSL.

```bash
uv pip install QCut
#or
uv add QCut
```

QCut does not install a simulator. The examples run on [Qiskit Aer](https://github.com/Qiskit/qiskit-aer): `uv pip install qiskit-aer`.

For IQM hardware and fake backends, install the extra, which holds Qiskit below 2.2:

```bash
uv pip install "QCut[iqm]"
```

See [Getting started](https://fiqci.fi/QCut/GettingStarted.html) for installing from source and other details.

# Quick start

Mark where to cut, split the circuit, build the experiment for the observables wanted,
run it, and put the expectation values back together:

```python
import QCut as ck
from QCut import cut, cutGate
from qiskit import QuantumCircuit
from qiskit.circuit.library import CXGate
from qiskit_aer import AerSimulator

circuit = QuantumCircuit(5)
for qubit in range(5):
    circuit.ry(0.4 + 0.3 * qubit, qubit)
circuit.cx(0, 1)
circuit.append(**cutGate(CXGate(), 1, 2))  # a gate cut
circuit.cx(2, 3)
circuit.append(cut(), [3])  # a wire cut
circuit.cx(3, 4)

observables = ["IIIIZ", "IIZII", "ZZIII"]

cut_circuit = ck.get_locations_and_subcircuits(circuit)
# On a device with a coupling map, transpile the subcircuits for it here:
# cut_circuit = ck.transpile_circuits(cut_circuit, backend)
experiment = ck.get_experiment_circuits(cut_circuit, observables)

job = ck.submit_experiments(experiment, backend=AerSimulator(), shots=4096)
print(ck.estimate_expectation_values(job.result()))
```

`[0.9204 0.3866 -0.0315]`, against exact values of `[0.9211 0.3806 -0.0292]`.

`find_cuts()` finds and places cuts automatically instead, and `ck.estimate_run(experiment)` calculates
what running an experiment will cost before submission. The
[usage guide](https://fiqci.fi/QCut/Usage.html) goes through each step.

## Several circuits at once

`CutEstimator` and `CutQuasiSampler` can run a list of cut circuits in one call, shaped like
[FiQCI-EMS](https://github.com/FiQCI/fiqci-ems)'s estimator and sampler:

```python
from QCut import CutEstimator, CutOptions, find_cuts

ghz = QuantumCircuit(6)
ghz.h(0)
for qubit in range(5):
    ghz.cx(qubit, qubit + 1)
found = find_cuts(ghz, options=CutOptions(finder_num_partitions=2))

estimator = CutEstimator(AerSimulator())
job = estimator.run([cut_circuit, found], [observables, "ZZZZZZ"], shots=4096)
print(job.result().expectation_values())
```

`[array([0.9160, 0.3853, -0.0328]), array(0.9999)]`

`CutQuasiSampler` reconstructs the distribution over the qubits a circuit measured instead.
See [Primitives](https://fiqci.fi/QCut/Primitives.html).

# Why QCut

Where one of QCut's joint decompositions applies, the same cuts cost less than with IBM's
[qiskit-addon-cutting](https://github.com/Qiskit/qiskit-addon-cutting), and QCut runs
fewer circuits for them, since it also merges the ones that come out identical:

| | QCut | addon |
| --- | --- | --- |
| three wires cut at the same point | γ 15, 81 circuits | γ 64, 1024 circuits |
| three rotations crossing one split | γ 7.16, 184 circuits | γ 10.5, 432 circuits |
| an `rzz` and an `rxx` on each of three crossing pairs | γ 115, 21296 circuits | γ 203, 93312 circuits |

Where none applies, as on a QAOA layer, gamma is the same and QCut still runs fewer
circuits.

BSC's [qdislib](https://github.com/bsc-wdc/qdislib) has the same ancilla gate cut as
QCut. Both reach the same gamma with it, and QCut runs about half the circuits:

| | QCut | qdislib |
| --- | --- | --- |
| four CNOTs between two pieces | γ 31, 512 circuits | γ 31, 992 circuits |
| a QAOA layer on 8 nodes | γ 50.3, 5011 circuits | γ 50.3, 16256 circuits |
| a chain of four pieces, two CZ gates across each boundary | γ 37.5, 1012 circuits | γ 343, 1624 circuits |

On the chain QCut first merges each boundary's two CZ gates into one gate, which cuts
for less than the two do together.

[`benchmarks/QCutVsAddon.ipynb`](./benchmarks/QCutVsAddon.ipynb) and
[`benchmarks/QCutVsQdislib.ipynb`](./benchmarks/QCutVsQdislib.ipynb) have the
comparisons, run with `uv sync --group benchmark` and `uv sync --group benchmark-qdislib`.

# Documentation

[fiqci.fi/QCut](https://fiqci.fi/QCut/). To build it locally:

```bash
uv sync --group docs
cd docs
uv run sphinx-build -v -b html . build/sphinx/html -W
```

# Acknowledgements

This project is built on top of [Qiskit](https://github.com/Qiskit/qiskit) which is licensed under the Apache 2.0 license.

# License

[Apache 2.0 license](https://github.com/JooNiv/QCut/blob/main/LICENSE)
