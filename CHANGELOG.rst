=========
Changelog
=========

**Version 2.7.0**
=================

Cut finding
-----------

- :code:`CutOptions.finder_candidates` defaults to :code:`"auto"` instead of 5. It
  costs at least 20 candidate partitions and goes on while they keep finding cheaper
  plans, up to 60. More candidates often find cheaper plans, sometimes by orders of
  magnitude.
- A candidate whose cuts repeat an earlier candidate's is not split or costed again.
- With :code:`ancilla_gate_cuts=True` and a qubit budget, :code:`find_cuts()` leaves
  room for the ancillas. It partitions as if each piece had fewer qubits, then splits
  with the whole budget, so the ancillas fit.

Faster experiment generation
----------------------------

- A block of communicating wire cuts builds each experiment circuit once. Before,
  circuits preparing the same state were built again for every measured outcome and
  only merged at submission.
- Observable settings that measure a subcircuit the same way, as well as equal terms
  of a generated or joint decomposition, share its experiment circuits. Fewer
  circuits are built and fingerprinted, which makes generation and deduplication faster.
- The joint decomposition of parallel rotation cuts is built once per experiment
  instead of twice, and reused by later experiments with the same gates.

Fixes
-----

- :code:`find_cuts()` raises a clear :code:`QCutError` for a circuit with unbound
  parameters on multi-qubit gates, instead of an unrelated :code:`TypeError` or error
  message. Parameters on single-qubit gates may still stay unbound.
- Splitting a circuit under a qubit budget no longer drops a piece that fits no
  budget and the partition is rejected properly.
- With :code:`ancilla_gate_cuts=True`, :code:`find_cuts()` no longer gives up at the
  first candidate partition whose ancillas do not fit the qubit budget, but tries the
  rest.

**Version 2.6.1**
=================

- :code:`find_cuts()` no longer returns subcircuits wider than :code:`finder_max_qubits`.
  A candidate partition that does not fit is skipped, and if none fits it raises
  :code:`QCutError` instead.

**Version 2.6.0**
=================

Gate cutting with ancillas
--------------------------

- Gate cuts between two subcircuits can share an ancilla qubit on each side, after
  A. W. Harrow and A. Lowe, PRX Quantum 6, 010316 (2025). Each two-qubit gate costs
  its optimal :code:`gamma`, and the gates between a pair of subcircuits are cut
  together. Two CZ gates with other gates between then cost
  :code:`gamma` 7 over 16 subexperiments rather than 9 over 36, and a generic
  two-qubit unitary costs its optimum over 16 rather than more over 58.
- New option :code:`CutOptions.ancilla_gate_cuts`, default :code:`"auto"`: ancillas
  are used only where they cost strictly less and fit :code:`max_qubits`, so circuits
  whose cuts are already optimal are cut exactly as before. :code:`True` always uses
  them, :code:`False` never does.
- A group holds every gate cut between its two subcircuits. When it is sampled, its
  terms are drawn one at a time rather than listed, so its size is not limited by
  :code:`max_exact_groups`.
- Circuit fingerprinting no longer redundantly synthesises unitary gates.
- When transpiling for a backend, each cut's block is routed onto the ancilla and the
  cut's qubit. Through IQM's transpiler a CZ stand-in does the routing, so this works
  on resonator machines too. Where routing still leaves the two uncoupled, the group
  falls back to the cuts without ancillas under :code:`"auto"`.
- See `Gate cutting with ancillas
  <https://fiqci.fi/QCut/theory/Hadamard_test_derivation.html>`__.

Faster experiment generation
----------------------------

- An experiment circuit is built once for each combination of terms of the cuts
  touching its subcircuit, rather than once per experiment group, and the groups
  share the same circuit. This leads to fewer circuits built in total.

Fixes
-----

- Counts are scaled to the shots each circuit was submitted at. A backend that returns
  fewer shots than requested no longer pulls the estimate towards zero, and its
  standard errors account for the shots it kept.
- Assigning :code:`QCut.DEFAULT_OPTIONS` now correctly changes the defaults.
- On qiskit 2.5, operations spanning several cuts are routed as one block again, instead
  of falling back to separate cuts

**Version 2.5.0**
=================

Primitives
----------

- New :code:`CutEstimator` and :code:`CutQuasiSampler`, shaped like
  `FiQCI-EMS <https://github.com/FiQCI/fiqci-ems>`__'s estimator and sampler.
  They run a list of cut circuits in one call and return a job, which gives
  each circuit's expectation values or quasi-probability distribution together with
  its standard error. See `Primitives <https://fiqci.fi/QCut/Primitives.html>`__.
- They take :code:`parameter_values`, bound into each circuit before its experiment is
  built. A sweep is the same circuit listed once per set of values. A circuit with a
  parameter left unbound is refused before anything is submitted.
- They do not transpile. A cut circuit for a backend with a coupling map has to be
  transpiled for that same backend with :code:`transpile_subcircuits()` first.
- :code:`CutCircuit` records the final measurements of the circuit it was split from as
  :code:`final_measurements` and :code:`uncut_num_clbits`, which is where the sampler
  reads the measured qubits from. :code:`find_cuts()` and
  :code:`get_locations_and_subcircuits()` fill them in.

Reorganised source
------------------

- Modules are regrouped in a more sensible way: :code:`QCut.model` (the cut circuit and its
  cut locations), :code:`QCut.pre_process` (was :code:`QCut.cutting`),
  :code:`QCut.transpilation`, :code:`QCut.job` and :code:`QCut.post_process`, with
  shared helpers in :code:`QCut.utils`. Everything exported from :code:`QCut` itself is
  unchanged.
- :code:`QCut.execution.circuit_knitting` is split into :code:`experiments`,
  :code:`dispatch`, :code:`waves`, :code:`submit`, :code:`estimate` and :code:`run`
  under :code:`QCut.execution`. :code:`run()`, :code:`run_cut_circuit()` and
  :code:`run_experiments()` are in :code:`QCut.execution.run`.
- The old module paths, such as :code:`QCut.execution.probabilities`,
  :code:`QCut.cutcircuit` or :code:`QCut.execution.circuit_knitting`, still import but
  raise a :code:`FutureWarning` naming the new path, and are planned to be removed in
  3.0. They give back the new modules, so a class imported from either path is the
  same class, and results pickled under the old paths still load.
- Helpers whose names start with an underscore are not public API, and those that moved
  to a different module than the rest of their file cannot be imported from the old
  path.
- Log records come from the new modules, e.g. :code:`QCut.execution.dispatch` or
  :code:`QCut.utils.backend` rather than :code:`QCut.execution.circuit_knitting`. A
  filter on :code:`QCut` still catches all of them.

Parallel backends
-----------------

- :code:`ParallelBackend` gives each batch to the backend with the fewest shots so far,
  rather than to the next one in turn, which put large batches of the same size on the
  same backend. :code:`submitted_shots` reports the shots each backend was given, and
  the backend is safe to call from several threads at once.

Standard errors
---------------

- New :code:`estimate_standard_errors()` gives an upper bound on the shot noise of each
  estimated expectation value, shaped like the values.
- A reconstructed distribution carries the same bound for its quasi-probabilities as
  :code:`QuasiProbabilities.standard_error`.

Sampling
--------

- A sampled decomposition without a :code:`seed` records the one it drew as
  :code:`CutExperiment.seed`.

Fixes
-----

- :code:`CutCircuit.assign_parameters()` and :code:`CutExperiment.assign_parameters()`
  bind parameters spread across several subcircuits.
- :code:`find_cuts()` no longer raises :code:`IndexError` for a circuit whose two-qubit
  gates act only on high-index qubits. The graph it partitions is now built without
  state shared between calls, which also stops two parts of one wire from sharing a
  node.
- :code:`find_cuts()` and :code:`get_locations_and_subcircuits()` add qubits that no
  cut separates from anything to an existing subcircuit, rather than returning each as
  a one-qubit subcircuit of its own. A cut that separates nothing is refused even when
  the circuit has such qubits.

Deprecations
------------

- Importing QCut with qiskit older than 2.1 raises a :code:`FutureWarning`. QCut 3.0 is
  planned to need qiskit 2.1 or newer.

Misc
----

- Dead and duplicated code removed throughout.


**Version 2.4.0**
=================

Submitting without blocking
---------------------------

- New :code:`submit_experiments()`, now the recommended way to run an experiment. It
  takes the same arguments as :code:`run_experiments()` and returns a :code:`QCutJob`
  once everything is submitted, without waiting for results. Its :code:`job_ids()`,
  :code:`status()`, :code:`statuses()`, :code:`done()`, :code:`cancel()` and
  :code:`result()` follow Qiskit's job interface, and :code:`partial_results()` reports
  each batch's wave, job id, status, circuit and shot count, and result once it is in.
- :code:`run_experiments()` is now :code:`submit_experiments(...).result()`. Its
  signature and return value are unchanged.
- Experiments whose wire cuts communicate return just as quickly. Wave zero is
  submitted before :code:`submit_experiments()` returns, and a thread of the job's own
  submits each later wave as soon as the one before it is in.
- A target refusing a batch part-way through no longer loses the jobs already queued.
  Nothing after it is submitted, the job reports :code:`ERROR`, and :code:`result()`
  raises the refusal.

**Version 2.3.0**
=================

Remove Qiskit-Aer dependency
----------------------------

- :code:`run()` and :code:`run_cut_circuit()` no longer default to :code:`AerSimulator()`;
  pass a backend or sampler. :code:`qiskit-aer` is no longer installed with QCut, so
  install it separately to simulate.
- :code:`transpile_subcircuits()` and :code:`transpile_experiments()` read a backend's
  public :code:`target` rather than :code:`_target`, which Aer never fills in. Transpiling
  for :code:`AerSimulator` works, and :code:`run_cut_circuit()` transpiles only for a
  backend with a coupling map.

Deduplicated experiment circuits
--------------------------------

- A run now submits each *distinct* experiment circuit once and shares its result with
  every slot it fills.
- :code:`shots` still means shots per circuit, so a run spends that many on each
  distinct circuit and the total drops by the same factor. What the old total bought
  was re-measuring circuits already measured. Sharing a sample between groups leaves the estimate unbiased,
  since the groups are summed rather than multiplied.
- :code:`estimate_run()` counts the circuits and shots that are actually submitted, so
  it still matches the run exactly.
- :code:`CutOptions(deduplicate=False)` restores one submission per slot.
  :code:`CutExperiment.num_circuits` is unchanged: it still counts the circuits the
  decomposition calls for.
- Experiments whose wire cuts communicate are unaffected for now. Their first wave
  already shares circuits between the groups that differ only in the label they answer.

**Version 2.2.0**
=================

Breaking changes
----------------

- A :code:`SparsePauliOp` is now **one** observable, the weighted sum of its terms, as
  it is for :code:`EstimatorV2`. It used to be read as a list of observables, one
  expectation value per Pauli, with its coefficients ignored. To keep that reading,
  pass the labels themselves: :code:`SparsePauliOp(["IZ", "ZI"])` becomes
  :code:`["IZ", "ZI"]`.
- The expectation values are shaped like the observables given, as an estimator's are,
  so one observable comes back as a zero-dimensional array and a list of :code:`n` as
  :code:`(n,)`.
- :code:`CutExperiment.observables` is now the :code:`ObservablesArray` that was asked
  for, and has no :code:`len()`, use :code:`.size` or :code:`.shape`. The Pauli terms
  the circuits actually measure are :code:`CutExperiment.observable_terms`.
- :code:`quasi_probabilities()`, :code:`nearest_probabilities()` and :code:`counts()`
  return, by default, the ten most likely bitstrings rather than all of them, most likely first.
  All three take :code:`top` for a different number and :code:`top=None` for the
  previous behaviour. Note that :code:`counts()` sums to :code:`shots` only with :code:`top=None` and
  Only :code:`quasi_probabilities()` gets cheaper this way since the other two project onto the
  nearest physical distribution first.

Reconstructing a distribution no longer costs :code:`2**k`
----------------------------------------------------------

- Reconstructing a distribution over :code:`k` qubits is now flat in :code:`k` rather
  than exponential in it with a proper reconstruction method. See `the 
  derivation <https://fiqci.fi/QCut/theory/Probability_reconstruction.html>`__.
- The distribution is held in that product form, so three new queries never expand it:
  :code:`top(count)` gives the most likely bitstrings, exactly, by branch and bound
  (measured at 17 ms and 0.2 MB for the top 100 of 2\ :sup:`24`, against 270 ms and
  384 MB just to hold the values); :code:`probability_of(bitstring)` gives one value in
  about 25 microseconds whatever :code:`k` is; and :code:`marginal(qubits)` gives a
  coarser distribution over a subset. :code:`probabilities()` returns every value as a
  numpy array.
- The observables of an experiment given :code:`qubits` are built on demand, so nothing
  pays for the :code:`2**k` Pauli labels unless it asks for them, and the weights
  between them and the terms are never written out at all. Estimating them with
  :code:`estimate_expectation_values()` still works.
- Reconstruction is now sparse, costing shots rather than :code:`2**num_qubits` per subcircuit.
- Fixed :code:`top()` skipping unmeasured outcomes

Observables as qiskit's estimator takes them
--------------------------------------------

- :code:`observables` now takes anything qiskit's estimator takes: a Pauli label, a
  :code:`Pauli`, a :code:`SparsePauliOp`, a :code:`SparseObservable` (qiskit 2.1+), a
  :code:`{label: coefficient}` mapping, or any nested sequence of those. Coefficients
  are applied rather than ignored.
- Projector terms are supported: :code:`0 1 + - r l`, whether written as labels or
  carried by a :code:`SparseObservable` (qiskit 2.1+).

**Version 2.1.4**
=================
- Small fixes to transpilation on IQM Star backends

**Version 2.1.3**
=================

- Reading results is orders of magnitude quicker. Each subcircuit is read once per group
  rather than walking every combination of their outcomes, and observables sharing a
  measurement setting are read together.
- :code:`get_experiment_circuits()` no longer raises :code:`CircuitError: register size
  error` on a transpiled subcircuit whose routing moved a qubit onto a wire a wire cut
  had ended. The qubits left to measure are counted by qubit rather than by the wire
  holding one.
- :code:`run()` and :code:`run_cut_circuit()` take :code:`run_options` as well.
- Added :code:`ParallelBackend`, which runs an experiment on several backends at once,
  each batch transpiled for the one about to run it.
  See `Running on several backends <https://fiqci.fi/QCut/Hardware.html#running-on-several-backends>`__.
- Added :code:`transpile_circuits()`, which takes a :code:`CutCircuit`, a
  :code:`CutExperiment` or plain circuits.
- :code:`transpile_experiments()` defaults to :code:`optimization_level=3` rather than
  :code:`0`, and no longer raises on a backend without a target, such as a simulator.

**Version 2.1.2**
=================

- :code:`transpile_subcircuits()` followed by :code:`get_experiment_circuits()` or
  :code:`run_cut_circuit()` no longer raises :code:`AttributeError` on a non IQM
  :code:`BackendV2`, such as :code:`GenericBackendV2` or one of IBM's.
- Generating experiment circuits is about a third quicker and takes about half the
  memory.
- A generated QPD, joint rotation cuts included, merges the gate's local unitaries into
  its operations instead of carrying them as separate gates, so the circuits hold about
  a third fewer instructions.
- :code:`CutExperiment.group_size` returns the number of circuits in a group, as
  documented, rather than the instruction count of the first subcircuit.

**Version 2.1.1**
=================

- :code:`run()` and :code:`run_cut_circuit()` take :code:`qubits` as well, and return the
  reconstructed distribution instead of expectation values when given it.
  :code:`observables` is optional on both, and passing neither or both raises.

**Version 2.1.0**
=================

Reconstructing a probability distribution
-----------------------------------------

- :code:`get_experiment_circuits()` takes :code:`qubits` in place of
  :code:`observables`, and :code:`estimate_probabilities()` then reconstructs the
  distribution over those qubits by an inverse Walsh-Hadamard transform. Costs
  :code:`2**k` observables but no extra circuits, since they share one measurement
  setting.
  See `the derivation <https://fiqci.fi/QCut/theory/Probability_reconstruction.html>`__.
- The result is a :code:`dict` of quasi-probabilities, which can be negative.
  :code:`nearest_probabilities()` gives the closest true distribution and
  :code:`counts()` scales it by the shots the experiment ran at, or by one of your own.
- A circuit carrying final measurements can be cut. They are removed on a copy, so the
  circuit passed in is left as it was.
- :code:`RawResult.shots` and :code:`CutExperiment.can_reconstruct_probabilities` are
  public, and the types the public functions return are importable from :code:`QCut`.

**Version 2.0.0**
=================

Breaking changes
----------------

- :code:`RawResult` no longer takes a :code:`samples` argument. It is now
  :code:`RawResult(results, shots, experiment=None)` and carries the experiment itself.
- :code:`RawResult.result()` keeps its shape but each subcircuit now holds a
  :code:`CircuitResult` containing what the backend or sampler returned, plus the shot scale and
  the label selection that group takes from it rather than a counts dict. Call
  :code:`.counts()` on one for the counts.
- Modules are grouped into subpackages: :code:`QCut.qpd`, :code:`QCut.cutting`,
  :code:`QCut.execution`, :code:`QCut.errors` and :code:`QCut.utils`. The names exported
  from :code:`QCut` are unchanged; code importing a module directly has to be updated.
- :code:`find_cuts()` is now deterministic and costs several candidate partitions before
  choosing, so it returns different, cheaper plans than 1.3.2 did for the same circuit.
- :code:`find_cuts()` now reads its configuration from a :code:`CutOptions` object rather than from keyword arguments. See
  `Options <https://fiqci.fi/QCut/Options.html>`__ and `Automatic cuts <https://fiqci.fi/QCut/examples/AutomaticCuts.html>`__ for details.
- Cut edge weights are :code:`log gamma` rather than :code:`gamma`, which also changes
  which cuts are chosen. See `Automatic cuts <https://fiqci.fi/QCut/examples/AutomaticCuts.html>`__.
- Subcircuits are no longer given empty classical registers, and an unused
  :code:`qpd_meas` register is dropped. Code reading registers by position rather than by
  name has to be updated.
- :code:`CutExperiment.expv_data()` is gone and :code:`estimate_expectation_values()`
  takes only the results, which now carry the experiment they came from. Replace
  :code:`estimate_expectation_values(results, experiment.expv_data())` with
  :code:`estimate_expectation_values(results)`.
  See `Usage <https://fiqci.fi/QCut/Usage.html>`__.
- :code:`get_experiment_circuits()` no longer modifies the :code:`CutCircuit` it is
  given, so one can be reused for several observable sets.
- :code:`transpile_subcircuits()` raises rather than quietly overriding when
  :code:`remove_final_rzs` or :code:`optimize_single_qubits` is passed for an IQM
  backend. Those rewrite a circuit that still carries cut placeholders; use
  :code:`transpile_experiments()` instead.
- :code:`perform_move_routing` now defaults to whether the backend needs it, on for a
  resonator device and off otherwise, and an explicit value is honoured either way.

Cutting arbitrary two-qubit gates
---------------------------------

- Any two-qubit gate can be cut, with the decomposition derived from its KAK
  coordinates. See `Gate cuts <https://fiqci.fi/QCut/examples/GateCuts.html>`__ and
  `Theory <https://fiqci.fi/QCut/Theory.html>`__.

Joint cutting of parallel rotation gates
----------------------------------------

- Single-axis rotation gates running in parallel between the same two partitions share
  one decomposition: two parallel :code:`rzz` cost 30 subexperiments instead of 36, three
  cost 132 instead of 216. On by default.
  See `the derivation <https://fiqci.fi/QCut/theory/Joint_rotation_derivation.html>`__.

Wire cuts with classical communication
--------------------------------------

- A block of parallel wire cuts can exchange the measured outcome, taking the overhead
  from :code:`4**n` to :code:`2**(n+1) - 1` and two wires from 64 subexperiments to 28.
  These run in waves. Used by default for blocks of two or more.
  See `the derivation <https://fiqci.fi/QCut/theory/LOCC_wire_derivation.html>`__.

Gate consolidation
------------------

- Runs of gates on the same qubit pair are merged before cutting, so the pair costs one
  cut. Runs need not be contiguous, gates that commute with the run are moved out of the
  way. On by default, and compared against not merging.
  See `Options <https://fiqci.fi/QCut/Options.html>`__.

Sampling instead of enumerating
-------------------------------

- The experiment can be sampled from the quasiprobability distribution rather than
  enumerated, which bounds the number of circuits when the exact count is out of reach.
  Automatic above 1000 groups. See `Options <https://fiqci.fi/QCut/Options.html>`__.

Configuration
-------------

- Added :code:`CutOptions`, collected once and carried through the run. Covers
  consolidation, joint cuts, wire cut communication, expansion strategy, sampling and the
  cut finder. See `Options <https://fiqci.fi/QCut/Options.html>`__.

Knowing what a cut costs
------------------------

- :code:`CutCircuit.gamma` is the sampling overhead of a split and
  :code:`CutCircuit.optimal_gamma` the least those same cuts could cost with every
  decomposition available. Both are closed form, so the cost of a plan can be read
  before any experiment circuits are built. :code:`CutExperiment` carries both forward.

Running on real hardware
------------------------

- Improved and fixed bugs in transpilation for real backends.
- Better IQM support: :code:`pip install "QCut[iqm]"`, and both transpile helpers use IQM's own
  transpiler for IQM backends, resonator machines included. Pass
  :code:`use_iqm_transpiler=False` to opt out.
  See `Usage <https://fiqci.fi/QCut/Usage.html>`__.
- Resonator devices are supported by both transpile helpers. Their MOVE gates are routed
  while the subcircuits still carry cut placeholders, which the routing pass used to
  drop along with the classical registers and the layout.
  :code:`use_iqm_transpiler=False` raises for them, since standard qiskit has no MOVE gate.
- :code:`transpile_experiments()` works on IQM backends.
- A block of parallel wire cuts is never bundled for a resonator device, which reports
  its qubits as fully coupled but has no two-qubit gate that avoids its resonator. Those
  cuts fall back to one block per wire rather than to the local decomposition.
- :code:`run_experiments()` also takes a V2 sampler as its :code:`backend`, on both the
  plain and the communicating execution path. Note that
  :code:`qiskit.primitives.StatevectorSampler` cannot be used, since it refuses
  mid-circuit measurements.
- Every batch of a wave is submitted before any of it is collected, so a run queues all
  of its jobs at once rather than waiting out each batch in turn.
- :code:`run_experiments()` takes :code:`run_options`, passed on to every :code:`run`
  call. A target that batches on its own account, such as
  `fiqci-ems <https://github.com/FiQCI/fiqci-ems>`__ does, is also given QCut's
  :code:`max_batch_size`, so it does not split a batch QCut has already sized.
- :code:`run()` and :code:`run_cut_circuit()` now take :code:`shots`.

Other
-----

- :code:`from QCut import *` no longer raises.
- Test suite split into tiers. See :code:`CONTRIBUTING.md`.
- Dropped pickle, experiment generation is much faster.
- :code:`finder_max_qubits` no longer raises when given as a list.
- Benchmarks against IBM's cutting addon, in :code:`benchmarks/`.

**Version 1.3.2**
=================
- Fix bug in how weights for different gates were being handled by `QCutFind`.

**Version 1.3.1**
=================
- Fix bug in `find_cuts()` where on circuits that already had the desired partition early return condition would return incorrect type.

**Version 1.3.0**
=================

Support for cutting SWAP and iSWAP gates
----------------------------------------

- Added support for cutting SWAP and iSWAP gates in addition to CZ gates and wire cuts.
    * Uses optimal QPDs instead of naively decomposing into CZ gates, resulting in significantly fewer subcircuits needed for the same number of cuts.
    * QCutFind also supports finding optimal cut locations for cutting SWAP and iSWAP gates.
    * Refactored codebase to support cutting arbitrary gates in a more modular way, making it easier to add support for cutting more gates in the future.
    * Check documentation for details on how to use.

**Version 1.2.0**
=================

Refactor `run_experiments()`
----------------------------

- Refactor `run_experiments()` to improve performance, flexibility, and code quality.
- `run_experiments()` now batches circuits into groups for more efficient execution on real hardware.
    * By default, circuits are grouped into batches of 100, but this can be adjusted with the `max_batch_size` parameter in `run_experiments()`.
- `run_experiments()` now returns a `RawResults` object instead of a list of preprocessed results. This is to allow for more flexible postprocessing of results, including support for custom postprocessing functions.
    * post processing now automatically happens when calling `get_expectation_values()` that now takes a `RawResults` object as an argument.

Add `RawResults` class
-----------------------

- The `RawResults` object contains the raw results from the backend, as well as metadata such as the number of shots and samples used.
    * This allows for more flexible postprocessing of results, including support for custom postprocessing functions.
    * Like a qiskit result object the `RawResults` has a `result()` method that returns the raw results from the backend. The format is currently quite messy and could be improved in future releases. 


Add logging
------------

- Added logging to the codebase to improve debuggability and provide more information about the execution of the code.
- Examples on how to use the logging can be found in the documentation.

Version 1.1.1
=============
- Fix `find_cut()` not passing `max_qubits` parameter to `get_locations_and_subcircuits()`, which caused incorrect cut_circuits to be returned.

Version 1.1.0
=============
- Small syntax change for placing wire cuts or cz cuts directly
    * Instead of :code:`cut_circuit.append(cut, [1])` now use :code:`cut_circuit.append(cut(), [1])`
    * Instead of :code:`cut_circuit.append(cutCZ, [0,1])` now use :code:`cut_circuit.append(**cutGate(CZGate(), 0, 1))`
    * Check documentation for details on how to use.
- Comprehensive refactor of codebase and documentation to improve readability and maintainability.

Version 1.0.2
=============
- Fix bug in transpile_experiments()
- Adjust supported qiskit and python versions to better match iqm-client
    * Drop Python 3.10 support
    * Drop qiskit 1.0 support
    * Supported versions now Python >= 3.11, < 3.13 and qiskit >= 1.1, < 3.0

Version 1.0.1
=============
- Fix typo in pyproject.toml

Version 1.0.0
=============
- Yanked due to pyproject.toml typo. Please use 1.0.1 instead.
- Support for Qiskit 2.x
- QCut now supports Qiskit 1.0+

Version 0.9.2
=============
- Minor fix

Version 0.9.1
=============
- Fixes for issues for subcircuit construction with Qiskit > 1.2
    - Qiskit version requirement updated to >= 1.0, < 2.0

Version 0.9.0
=============
- Migrate from index based Z-observables to Qiskit's SparsePauliOps
    * The observables parameter for all functions now takes a list of Qiskit's :code:`SparsePauliOp` objects instead of lists of qubit indices.
    * This allows for more general observables to be calculated, including multi-qubit observables and observables with different Pauli operators.
    * Check documentation for details on how to use.

Version 0.8.0
=============
- Support for cutting 2 qubit gates
    * Added :code:`cutGate` function for cutting 2 qubit gates directly.
    * Cutting done by transpiling the 2 qubit gate into a cut CZ gate with appropriate basis changes.
    * For non CZ family gates this results in suboptimal decompositions. More optimised decompositions will be added in future releases.
    * Check documentation for details on how to use.

Version 0.7.0
=============
- Rework transpilation workflow
    * Transpilation now done per subcircuit instead of per experiment circuit.
         * Per experiment transpilation still provided for more control.
         * Users can of course still manually transpile circuits before passing to QCut.
    * This greatly reduces the number of transpilation calls needed, improving performance.
    * Check documentation for details on how to use.
- Bug fixes

Version 0.6.0
=============
- Support cutting CZ gates
    * Added support for cutting CZ gates in addition wire cuts.
    * Check documentation for details on how to use.
- Added automatic cut finding feature
    * Added :code:`QCutFind` module for automatically finding good cut locations in a circuit.
    * Check documentation for details on how to use.
- Bug fixes
- Drop windows support for the time being due to METIS issues
    * Windows users should use WSL

Version 0.3.0
=============
- Support for IQM Qiskit 17.8
    * Added support for IQM Qiskit 17.8.
- Removed built in :code:`mitigate` flag
- Bug fixes
- Remove old two qubit gate :code:`CutWire` operation
    * Users using the old method can consult documentation for migration help

Version 0.2.4
=============
- Bugfix for incorrect partitioning for cases where there are multiple cuts on a single wire

Version 0.2.3
=============
- Major optimisation on :code:`_move_to_new_wire` method.
    * Old version took around 11s for a random circuit with depth of 50 and 50 qubits.
    * New version takes around 0.2s for the same circuit.

Version 0.2.2
=============
- Bugfix for array overflow in :code:`get_experiment_circuits`

Version 0.2.1
=============
- Hotfix for incorrect version of qiskit-aer in pyproject.toml.
- Fix pypi workflow

Version 0.2.0
=============
- Single qubit cut gate now the default cut method
    * Greatly simplifies placing cuts.
    * Old two qubit gate deprecated and will be removed soon.
    * Check out documentation for migration help.

Version 0.1.3
=============
- Hotfix for source files not included in pypi build.
    * 0.1.0 - 0.1.2 not installable.

Version 0.1.2
=============
- Add Qiskit 1.0 support.
    * Supported versions now >= 0.45.3, < 1.2.
    * No workflow changes. No migration required.
    * Compatible with qiskit-iqm 13.15
- Add Python 3.11 support.
    * Supported versions now >= 3.9, < 3.12.
- Fix bug in :code:`_get_bounds()` method.
- Use :code:`pickle.loads(pickle.dumps())` instead of :code:`deepcopy()` in :code:`_get_experiment_circuits()`.
    * Slight performance improvement.
- Revert back to vx.x.x versioning scheme.


Version 0.1.1
=============

- Code quality improvements:
    * Move to pyproject.toml. Contents of ruff.toml and setup.py now live in pyproject.toml.
    * Relative imports are now absolute imports.
    * All images are now located under the _static folder.
- Added Github workflows:
    * Added github actions workflows for building the documentation and testing that the documentation can be built.
    * Added github actions workflows for testing the code.
    * Added github actions workflows for publishing to pypi.
    * Added github actions workflows for linting.
- Revamped documentation:
    * Documentation now uses the Book theme.
    * Fixed all warnings from sphinx when building the documentation.
    * Fixed spelling mistakes.
    * Added a new page for the changelog.
- README now contains the information to build the docs.
- Change versioning scheme to "x.x.x" instead of "vx.x.x".

Version 0.1.0
=============

- First release
