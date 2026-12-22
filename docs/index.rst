QCut documentation
==================

QCut is a quantum circuit knitting package capable of efficiently partitioning
quantum circuits with wire and gate cuts using advanced LOCC and joint rotation decompositions
along with the standard local decompositions. It is designed to be compatible with Qiskit and should
be compatible with any Qiskit programmable backend but has been especially designed to be compatible
with IQM’s qpus and the Finnish Quantum Computing Infrastructure (`FiQCI <https://fiqci.fi/>`__).

QCut has been built at CSC - IT Center for Science (Finnish IT Center for Science)

.. toctree::
   :maxdepth: 1
   :caption: Guide

   GettingStarted
   Usage

.. toctree::
   :maxdepth: 1
   :caption: Further reading

   Notebooks
   Theory

.. toctree::
   :maxdepth: 1
   :caption: Reference

   QCut
   Changelog

.. toctree::
   :maxdepth: 1
   :caption: About

   Acknowledgement
   License

Why QCut
--------

``benchmarks/QCutVsAddon.ipynb`` in the repository compares QCut against IBM's
`qiskit-addon-cutting <https://github.com/Qiskit/qiskit-addon-cutting>`__ given the same
cuts: the gamma each achieves, how many circuits that comes to, how long they take to
generate and read back, and what the two cut finders settle on under the same qubit
budget. ``benchmarks/QCutVsQdislib.ipynb`` does the same against BSC's
`qdislib <https://github.com/bsc-wdc/qdislib>`__, which has the same ancilla gate cut as
QCut.

.. code:: bash

   uv sync --group benchmark            # QCutVsAddon
   uv sync --group benchmark-qdislib    # QCutVsQdislib

Where one of QCut's joint decompositions applies, the same cuts cost less than with the
addon, and QCut runs fewer circuits for them, since it also merges the ones that come out
identical:

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * -
     - QCut
     - addon
   * - three wires cut at the same point
     - gamma 15, 81 circuits
     - gamma 64, 1024 circuits
   * - three rotations crossing one split
     - gamma 7.16, 184 circuits
     - gamma 10.5, 432 circuits
   * - an ``rzz`` and an ``rxx`` on each of three crossing pairs
     - gamma 115, 21296 circuits
     - gamma 203, 93312 circuits

Where none applies, as on a QAOA layer, gamma is the same and QCut still runs fewer
circuits. Turning consolidation, joint rotation cutting, communicating wire cuts and the
ancilla gate cut off reproduces the addon's gamma in every case the notebook measures,
which is what says the difference is those four and not something else.

Against qdislib, both reach the same gamma with the ancilla gate cut, and QCut runs about
half the circuits:

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * -
     - QCut
     - qdislib
   * - four CNOTs between two pieces
     - gamma 31, 512 circuits
     - gamma 31, 992 circuits
   * - a QAOA layer on 8 nodes
     - gamma 50.3, 5011 circuits
     - gamma 50.3, 16256 circuits
   * - a chain of four pieces, two CZ gates across each boundary
     - gamma 37.5, 1012 circuits
     - gamma 343, 1624 circuits

On the chain QCut first merges each boundary's two CZ gates into one gate, which cuts for
less than the two do together.
