"""Tests for WorkerLimits.calculate (pure CPU-based worker budget)."""
import os
import subprocess
import sys
from pathlib import Path

from backend.services.worker_limits import WorkerLimits


def test_calculate_is_cpu_based_and_sane():
    lim = WorkerLimits.calculate(cpu_override=8)
    assert lim.cpu_count == 8
    assert lim.calibration_detect >= 2
    assert lim.workspace_scan >= 2
    assert lim.signature_scan_inflight >= 4
    # Quality and signature sweeps share the lightweight IO-bound budget.
    assert lim.quality_scan_inflight == lim.signature_scan_inflight


def test_dead_fields_removed():
    lim = WorkerLimits.calculate(cpu_override=4)
    assert not hasattr(lim, "workspace_sweep")
    assert not hasattr(lim, "enhancement")
    assert not hasattr(lim, "total_potential_workers")


def test_headless_modules_import_without_qt():
    """The CLIs size their pools with WorkerLimits and load corner files without PyQt6."""
    code = (
        "import sys\n"
        "import backend.services.calibration_corners_io, backend.services.worker_limits, backend.dataset_layout\n"
        "print(sorted(name for name in sys.modules if name.startswith('PyQt6')))\n"
    )
    src = Path(__file__).resolve().parents[1] / "src"
    env = dict(os.environ, PYTHONPATH=str(src))
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert result.stdout.strip().splitlines()[-1] == "[]"
