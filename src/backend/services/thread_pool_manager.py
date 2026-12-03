"""Centralized thread pool management to avoid resource saturation.

Provides coordinated thread pools across the application, sized by WorkerLimits (worker_limits.py).
"""
from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import QThreadPool

from backend.services.worker_limits import WorkerLimits


class ThreadPoolManager:
    """Manages application-wide thread pools with resource coordination.

    Provides:
    - Single global QThreadPool instance
    - Dedicated calibration pool with limits
    - Worker limits configuration
    - Resource usage visibility
    """

    def __init__(self, worker_limits: Optional[WorkerLimits] = None) -> None:
        """Initialize thread pool manager.

        Args:
            worker_limits: Pre-calculated limits, or None to auto-calculate
        """
        self.limits = worker_limits or WorkerLimits.calculate()

        # Global pool - used for most background work
        pool = QThreadPool.globalInstance()
        if pool is None:
            raise RuntimeError("QThreadPool.globalInstance() returned None")
        self._global_pool = pool
        # Don't exceed reasonable limits even on high-core machines
        self._global_pool.setMaxThreadCount(min(16, max(4, self.limits.cpu_count)))

        # Dedicated calibration pool to isolate heavyweight work
        self._calibration_pool: Optional[QThreadPool] = None

    def global_pool(self) -> QThreadPool:
        """Get the global thread pool for general background work."""
        return self._global_pool

    def calibration_pool(self) -> QThreadPool:
        """Get or create dedicated calibration thread pool.

        The manager owns it (no Qt parent), as it does the global pool: every viewer of the
        process gets the same pool, so it must outlive any one of them.

        Returns:
            QThreadPool configured for calibration work
        """
        if self._calibration_pool is None:
            pool = QThreadPool()
            pool.setMaxThreadCount(self.limits.calibration_detect)
            self._calibration_pool = pool

        # Should never be None after creation above
        assert self._calibration_pool is not None, "Calibration pool creation failed"
        return self._calibration_pool

    def get_limits(self) -> WorkerLimits:
        """Get current worker limits configuration."""
        return self.limits

    def active_thread_count(self) -> int:
        """Get total active threads across all managed pools.

        Returns:
            Number of currently active threads
        """
        count = self._global_pool.activeThreadCount()
        pool = self._calibration_pool
        if pool is not None:
            count += pool.activeThreadCount()
        return count

    def max_thread_count(self) -> int:
        """Get maximum possible threads across all pools.

        Returns:
            Maximum thread count configured
        """
        count = self._global_pool.maxThreadCount()
        pool = self._calibration_pool
        if pool is not None:
            count += pool.maxThreadCount()
        return count


# Global singleton instance
_POOL_MANAGER: Optional[ThreadPoolManager] = None


def get_thread_pool_manager(reset: bool = False) -> ThreadPoolManager:
    """Get or create the global ThreadPoolManager singleton.

    Args:
        reset: If True, recreate the manager (for testing)

    Returns:
        ThreadPoolManager instance
    """
    global _POOL_MANAGER
    if _POOL_MANAGER is None or reset:
        _POOL_MANAGER = ThreadPoolManager()
    return _POOL_MANAGER
