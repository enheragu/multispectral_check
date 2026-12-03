"""CPU-based worker budget shared by the GUI thread pools and the headless tools.

Qt-free, so CLI modules (corner-file loading, scripts/*_cli.py) size their executors the
same way as the GUI without importing PyQt6.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class WorkerLimits:
    """Calculated worker limits based on CPU count and application needs."""

    cpu_count: int
    calibration_detect: int
    workspace_scan: int
    signature_scan_inflight: int
    quality_scan_inflight: int

    @classmethod
    def calculate(cls, cpu_override: Optional[int] = None) -> "WorkerLimits":
        """Calculate optimal worker limits based on available CPUs.

        Strategy:
        - Reserve 1-2 cores for UI thread and OS
        - Distribute remaining cores among heavyweight operations
        - Limit total concurrent workers to avoid thrashing

        Args:
            cpu_override: Override detected CPU count (for testing/tuning)

        Returns:
            WorkerLimits with calculated values
        """
        cpu = cpu_override or os.cpu_count() or 4

        # Reserve cores for UI and system
        available = max(2, cpu - 1)

        # Calibration image workers: threads spend most time waiting on futures,
        # so we can run more of them without CPU contention.
        calibration_workers = max(2, min(8, cpu - 2))

        # Workspace scan/sweep: Python-heavy (GIL-bound), keep conservative.
        workspace_workers = max(2, min(6, available // 2))

        # Lightweight inflight limits (IO-bound)
        lightweight_limit = max(4, min(8, available))

        return cls(
            cpu_count=cpu,
            calibration_detect=calibration_workers,
            workspace_scan=workspace_workers,
            signature_scan_inflight=lightweight_limit,
            quality_scan_inflight=lightweight_limit,
        )
