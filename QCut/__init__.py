"""Init circuit knitting."""  # noqa: N999

import sys
import types
from importlib.metadata import PackageNotFoundError, version

from QCut import options as _options
from QCut.execution.estimate import JobEstimate, RunEstimate, estimate_run
from QCut.execution.experiments import get_experiment_circuits
from QCut.execution.parallel import ParallelBackend
from QCut.execution.run import run, run_cut_circuit, run_experiments
from QCut.execution.submit import submit_experiments
from QCut.job.cutresult import CircuitResult, RawResult
from QCut.job.handle import PartialBatch, QCutJob
from QCut.options import CutOptions
from QCut.post_process.postprocess import (
    estimate_expectation_values,
    estimate_standard_errors,
)
from QCut.post_process.probabilities import (
    QuasiProbabilities,
    estimate_probabilities,
)
from QCut.pre_process.circuit_preparation import (
    get_locations_and_subcircuits,
)
from QCut.pre_process.consolidate import consolidate_two_qubit_blocks
from QCut.primitives import CutEstimator, CutQuasiSampler
from QCut.QCutFind import find_cuts
from QCut.qpd.qpd_gates import cut, cutCZ, cutGate, cutISWAP, cutSWAP
from QCut.transpilation.transpile_cut_circuits import (
    transpile_circuits,
    transpile_experiments,
    transpile_subcircuits,
)
from QCut.utils.deprecation import install_moved_module_finder, warn_if_old_qiskit
from QCut.utils.observables import ObservablesLike

install_moved_module_finder()
warn_if_old_qiskit()
del install_moved_module_finder, warn_if_old_qiskit

try:
    __version__ = version("QCut")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "unknown"
finally:
    del version, PackageNotFoundError


class _QCutModule(types.ModuleType):
    """Makes ``QCut.DEFAULT_OPTIONS`` the same setting as ``QCut.options``'s.

    A plain import would copy the value, and reassigning the copy would change nothing.
    """

    @property
    def DEFAULT_OPTIONS(self) -> CutOptions:  # noqa: N802
        return _options.DEFAULT_OPTIONS

    @DEFAULT_OPTIONS.setter
    def DEFAULT_OPTIONS(self, value: CutOptions) -> None:  # noqa: N802
        from QCut.errors.qcuterror import QCutError

        if not isinstance(value, CutOptions):
            raise QCutError(
                f"DEFAULT_OPTIONS must be a CutOptions, got {type(value).__name__}"
            )
        _options.DEFAULT_OPTIONS = value


sys.modules[__name__].__class__ = _QCutModule
del sys, types

__all__ = [
    "CutEstimator",
    "CutQuasiSampler",
    "ParallelBackend",
    "transpile_circuits",
    "transpile_experiments",
    "transpile_subcircuits",
    "estimate_expectation_values",
    "estimate_standard_errors",
    "estimate_run",
    "get_experiment_circuits",
    "get_locations_and_subcircuits",
    "run",
    "run_cut_circuit",
    "run_experiments",
    "submit_experiments",
    "QCutJob",
    "PartialBatch",
    "cut",
    "cutCZ",
    "cutSWAP",
    "cutISWAP",
    "cutGate",
    "find_cuts",
    "CutOptions",
    "DEFAULT_OPTIONS",
    "consolidate_two_qubit_blocks",
    "estimate_probabilities",
    "QuasiProbabilities",
    "RunEstimate",
    "JobEstimate",
    "RawResult",
    "CircuitResult",
    "ObservablesLike",
]
