"""Sweep runner shared by the workspace batch operations.

run_sweeps_on_session applies a SweepConfig to one loaded DatasetSession; the
workspace dialog drives it over every dataset and aggregates the per-dataset
SweepResult values into a BatchSweepResult.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, TYPE_CHECKING

from backend.utils.duplicates import incomplete_sweep_message
from common.log_utils import log_debug
from common.ui_messages import incomplete_dataset_line

if TYPE_CHECKING:
    from backend.services.dataset_session import DatasetSession
    from backend.services.patterns.pattern_matcher import PatternMatcher
    from backend.services.progress_reporter import ProgressReporter


@dataclass
class SweepConfig:
    """Configuration for batch sweep operations."""
    run_missing: bool = False
    run_duplicates: bool = False
    run_quality: bool = False
    run_patterns: bool = False
    restore_all: bool = False
    delete_marked: bool = False
    matcher: Optional["PatternMatcher"] = None


@dataclass
class SweepResult:
    """Result from processing a single dataset."""
    dataset_name: str
    restored: int = 0
    deleted: int = 0
    duplicates: int = 0
    blurry: int = 0
    motion: int = 0
    patterns: int = 0
    success: bool = True
    error: Optional[str] = None

    def fail(self, message: str) -> None:
        """Record a problem of this dataset; several problems are joined in error."""
        self.success = False
        self.error = f"{self.error}; {message}" if self.error else message

    def summary_parts(self) -> List[str]:
        """Return list of non-zero result descriptions, and the error of a failed dataset."""
        parts = []
        if self.restored:
            parts.append(f"restored {self.restored}")
        if self.deleted:
            parts.append(f"deleted {self.deleted}")
        if self.duplicates:
            parts.append(f"dups {self.duplicates}")
        if self.blurry or self.motion:
            parts.append(f"blur {self.blurry}/motion {self.motion}")
        if self.patterns:
            parts.append(f"patterns {self.patterns}")
        if self.error:
            parts.append(self.error)
        return parts


@dataclass
class BatchSweepResult:
    """Aggregated result from processing multiple datasets."""
    total_datasets: int = 0
    processed: int = 0  # datasets the sweeps went through (not the skipped or unopened ones)
    failed: int = 0
    restored: int = 0
    deleted: int = 0
    duplicates: int = 0
    blurry: int = 0
    motion: int = 0
    patterns: int = 0
    results: List[SweepResult] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)  # about the whole run, e.g. a sweep that could not run

    def add(self, result: SweepResult) -> None:
        """Add a single dataset result to the batch."""
        self.results.append(result)
        self.processed += 1
        if not result.success:
            self.failed += 1
        self.restored += result.restored
        self.deleted += result.deleted
        self.duplicates += result.duplicates
        self.blurry += result.blurry
        self.motion += result.motion
        self.patterns += result.patterns

    def add_not_opened(self, name: str, error: str) -> None:
        """A dataset that could not be opened (its load raised): named among the failures,
        not counted as processed."""
        self.results.append(SweepResult(dataset_name=name, success=False,
                                        error=f"could not be opened: {error}"))
        self.failed += 1

    def failure_lines(self) -> List[str]:
        """One "dataset: error" line per dataset whose sweeps failed or were incomplete, or
        that could not be opened."""
        return [f"{r.dataset_name}: {r.error}" for r in self.results if not r.success]


def run_sweeps_on_session(
    session: "DatasetSession",
    config: SweepConfig,
    cancel_check: Optional[Callable[[], bool]] = None,
    reporter: Optional["ProgressReporter"] = None,
    *,
    name: Optional[str] = None,
) -> SweepResult:
    """Run configured sweeps on a single dataset session.

    This is the core sweep logic - used by both single dataset and batch operations. A
    pattern sweep needs a matcher with patterns: without one it does not run (the caller
    says so once for the whole run). The missing-pair sweep reports a dataset whose missing
    pairs cannot be told (DatasetSession.incomplete_datasets), and each sweep the images
    that could not be read.

    Args:
        session: Loaded DatasetSession
        config: Which sweeps to run
        cancel_check: Optional cancellation check
        reporter: Optional progress reporter
        name: How the result names the dataset (e.g. "collection/dataset"); its folder name
            by default

    Returns:
        SweepResult with counts from each operation
    """
    if name is None:
        name = session.dataset_path.name if session.dataset_path else "unknown"
    result = SweepResult(dataset_name=name)

    def is_cancelled() -> bool:
        if cancel_check and cancel_check():
            return True
        if reporter and reporter.is_cancelled():
            return True
        return False

    try:
        if config.restore_all and not is_cancelled():
            result.restored = session.restore_from_trash()

        if config.run_missing and not is_cancelled():
            session.run_missing_pair_sweep()
            for problems in session.incomplete_datasets().values():
                result.fail(incomplete_dataset_line(problems))

        # An image that cannot be read leaves the duplicate or quality sweep incomplete:
        # reported in the result, while the following sweeps still run.
        if config.run_duplicates and not is_cancelled():
            failed_bases: List[str] = []
            result.duplicates = session.run_duplicate_sweep(
                cancel_check=is_cancelled,
                reporter=reporter,
                failed_bases=failed_bases,
            )
            if failed_bases:
                result.fail(incomplete_sweep_message(failed_bases, session.total_pairs()))

        if config.run_quality and not is_cancelled():
            failed_bases = []
            result.blurry, result.motion = session.run_quality_sweep(
                cancel_check=is_cancelled,
                reporter=reporter,
                failed_bases=failed_bases,
            )
            if failed_bases:
                result.fail(incomplete_sweep_message(
                    failed_bases, session.total_pairs(), sweep="Quality"))

        if config.run_patterns and config.matcher and config.matcher.has_patterns and not is_cancelled():
            failed_bases = []
            result.patterns = session.run_pattern_sweep(
                config.matcher,
                cancel_check=is_cancelled,
                reporter=reporter,
                failed_bases=failed_bases,
            )
            if failed_bases:
                result.fail(incomplete_sweep_message(
                    failed_bases, session.total_pairs(), sweep="Pattern"))

        if config.delete_marked and not is_cancelled():
            outcome = session.delete_marked_entries()
            result.deleted = outcome.moved

    except Exception as e:
        result.fail(str(e))
        log_debug(f"Sweep error on {result.dataset_name}: {e}", "BATCH")

    return result

