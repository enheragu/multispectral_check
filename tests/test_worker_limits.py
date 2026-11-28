"""Tests for WorkerLimits.calculate (pure CPU-based worker budget)."""
from backend.services.thread_pool_manager import WorkerLimits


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
