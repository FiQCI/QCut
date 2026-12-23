Options
=======

A :class:`~QCut.options.CutOptions` configures a cutting run. Pass it once to
``find_cuts``, ``get_locations_and_subcircuits`` or ``run``, and the resulting
``CutCircuit`` and ``CutExperiment`` carry it from there.

.. code:: python

   from QCut import CutOptions, find_cuts

   options = CutOptions(finder_num_partitions=3, consolidate="never")
   cut_circuit = find_cuts(circuit, options=options)

``CutOptions`` is frozen: ``options.replace(...)`` gives a modified copy, and assigning
``QCut.DEFAULT_OPTIONS`` changes the defaults for the whole process. The
:doc:`options notebook <notebooks/QCutOptionsExample>` has more examples.

Decompositions
--------------

.. list-table::
   :header-rows: 1
   :widths: 22 12 22 44

   * - Option
     - Default
     - Values
     - What it does
   * - ``consolidate``
     - ``"auto"``
     - ``"auto"``, ``"always"``, ``"never"``, or ``True`` / ``False`` for always / never
     - Merges runs of gates on the same qubit pair into one gate before cutting.
       ``"auto"`` costs the plan both ways and keeps the cheaper one.
   * - ``joint_rotation_cuts``
     - ``True``
     - ``True``, ``False``
     - Cuts parallel single-axis rotation gates between the same two subcircuits with
       one decomposition. See :doc:`GateCuts`.
   * - ``ancilla_gate_cuts``
     - ``"auto"``
     - ``"auto"``, ``True``, ``False``
     - Cuts all gates between two subcircuits together, with one ancilla qubit on each
       side. ``"auto"`` does so only where it is cheaper and the ancillas fit the qubit
       budget. With ``True``, the cut finder leaves room in the budget for the
       ancillas. See :doc:`theory/Hadamard_test_derivation`.
   * - ``wire_cut_communication``
     - ``"auto"``
     - ``"auto"``, ``"always"``, ``"never"``, or ``True`` / ``False`` for always / never
     - Lets the two sides of a wire cut share the measured outcome, which lowers gamma
       for :math:`n` wires from :math:`4^n` to :math:`2^{n+1} - 1`. ``"auto"`` uses it
       for blocks of two or more wires. See :doc:`WireCuts`.

Building the experiment
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 22 12 22 44

   * - Option
     - Default
     - Values
     - What it does
   * - ``expansion``
     - ``"auto"``
     - ``"auto"``, ``"exact"``, ``"sample"``
     - Whether to build every combination of decomposition terms or to sample them.
       ``"auto"`` builds every combination up to ``max_exact_groups`` and samples above.
   * - ``max_exact_groups``
     - ``1000``
     - an integer, at least 1
     - The largest number of term combinations ``"auto"`` still builds in full.
   * - ``num_samples``
     - ``None``
     - an integer, at least 1, or ``None``
     - How many term combinations to draw when sampling. ``None`` draws
       ``max_exact_groups``.
   * - ``seed``
     - ``None``
     - an integer or ``None``
     - Seeds the sampling and the cut finder. Without one, sampling draws a seed and
       keeps it as ``CutExperiment.seed``.
   * - ``deduplicate``
     - ``True``
     - ``True``, ``False``
     - Runs each distinct circuit once and shares its result between every group that
       uses it.

Finding cuts
------------

These are read by ``find_cuts``. See :doc:`AutomaticCuts`.

.. list-table::
   :header-rows: 1
   :widths: 22 12 22 44

   * - Option
     - Default
     - Values
     - What it does
   * - ``finder_num_partitions``
     - ``None``
     - an integer, at least 1, or ``None``
     - How many pieces to cut the circuit into. With neither this nor
       ``finder_max_qubits`` set, the finder cuts it in two.
   * - ``finder_max_qubits``
     - ``None``
     - an integer, a list with one integer per piece, or ``None``
     - The most qubits a piece may have.
   * - ``finder_cut_mode``
     - ``"both"``
     - ``"both"``, ``"wire"``, ``"gate"``
     - Which kinds of cut the finder may place.
   * - ``finder_candidates``
     - ``"auto"``
     - ``"auto"``, or an integer, at least 1
     - How many candidate partitions to cost before keeping the cheapest. More can find
       a cheaper plan, at more finder time. ``"auto"`` costs at least 20 and goes on
       while they keep finding cheaper plans, up to 60.
