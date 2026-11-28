<p align="center">
  <img
    src="../src/frontend/resources/media/banner.png"
    alt="Multispectral Dataset Viewer"
    width="60%"
  />
</p>

# Design Philosophy

## Overview
Management and validation system for multispectral (LWIR and visible) datasets, with tools for calibration, labeling, and quality analysis.

This file collects the design principles and guidelines that the codebase follows. Keep it compact, without long examples of what the principles already explain.

---

## Why Read This?

These are the key decisions that make the codebase:
- **Maintainable**: Clear ownership, no scattered state
- **Testable**: Atomic operations, pure backend logic
- **Performant**: Smart caching, controlled concurrency
- **Debuggable**: Centralized logging, fail-fast validation


## 1. Architecture: Backend / Frontend / Common

**Clear separation between business logic and GUI**:
- **backend/**: Business logic. NO UI widgets (`QMessageBox`, `QDialog`, `QFileDialog`, `QMenu`) and NO imports from `frontend.*`. `tests/test_layering.py` enforces this boundary. It fails if any module under `src/backend` imports from `frontend` or from `PyQt6.QtWidgets`. Imaging and core Qt (`QtGui`, `QtCore`) are allowed in the backend. For example, `backend/utils/calibration.py` and `backend/utils/stereo_alignment.py` use `QtGui` (`QPixmap`, `QImage`). The backend↔frontend decoupling mechanism is **Qt signals** (`pyqtSignal`) plus threading (`QObject`, `QRunnable`, `QThreadPool`). The backend emits, and the frontend connects.
- **frontend/**: Qt-dependent UI. Widgets, dialogs, user interactions. Delegates logic to the backend.
- **common/**: Shared utilities and constants used by the backend AND the frontend:
  - `log_utils.py`: centralized logging with timestamps, plus the optional session-log file sink
  - `dict_helpers.py`: safe navigation of nested dicts
  - `yaml_utils.py`: `load_yaml`/`save_yaml` and metadata field helpers
  - `timing.py`: performance monitoring and decorators
  - `reasons.py`: `REASON_*` constants, `AUTO_REASONS`, `REASON_CHOICES`/`REASON_STYLES`/`REASON_SHORTCUTS`
  - `crash_reporter.py`: session log, crash bundle on an unhandled exception, and on-demand report bundle
  - `ui_messages.py`: shared UI strings and message formatters
  - `cancel_controller.py`: `CancelController`, the registry of cancellable background tasks

**Rule**: `common/` holds modules with no Qt widgets and no imports from `backend` or `frontend`, so any layer can use them, whichever uses them today. Code that depends on backend services goes in `backend/utils/`.

**Type Safety**: Backend has stricter type checking (mypy.ini). Frontend is more permissive due to Qt complexity.

---

## 2. Single Source of Truth: cache_data

**Problem**: Distributed state caused inconsistencies, O(n) conversions on every access.

**Solution**: `cache_data` dict is the only mutable source of truth. The full schema is defined once in `viewer_state.py::_empty_cache_data()` (marks, reason_counts, calibration, reproj_errors, extrinsic_errors, overrides, archived, sweep_flags, plus runtime-only `_`-prefixed fields). Read it there, and do not duplicate it:
```python
cache_data = {
    "marks": {},           # Dict[str, Dict] - base → {reason: str, auto: bool}
    "overrides": set(),    # Set[str] in memory, List in YAML
    "calibration": {},     # Nested dict with results, outliers, etc.
    # ... see viewer_state.py::_empty_cache_data() for the full set
}
```

**Unified marks format**:
```yaml
# Unified format:
marks:
  base_001:
    reason: duplicate
    auto: true
  base_002:
    reason: blurry
    auto: false
```

**Rules**:
- Properties are **read-only views** computed from cache_data
- To modify: access `cache_data` directly, NEVER through properties
- **Set↔List conversion only through `backend/utils/cache.py`**: `_normalize_dataset_entry()` (List→Set on load) and `serialize_dataset_entry()` (Set→List on save), built on `overrides_from_yaml()` and `overrides_to_yaml()`. Code that converts elsewhere (such as the dataset entry kept in the global cache) calls these helpers.
- mypy flags an assignment to a read-only property. It does not catch in-place changes to the dict or set that a property returns.

---

## 3. Data Ownership: Who produces, manages

**Hierarchy**: Workspace (aggregates) → Collection (aggregates) → Dataset (produces)

**Dataset** (low level):
- ✅ Produces and stores: marks (with embedded auto flag), calibration corners and results, labels, sweep_flags
- ✅ Files: the dataset-level files listed in [§9](#9-cache-files--persistence)

**Collection** (mid level):
- ✅ Aggregates child data with namespacing (`child/base`)
- ✅ Distributes changes back to children
- ❌ Does NOT have its own cache, does NOT produce data

**Workspace** (high level):
- ✅ Unified view, coordinates sweeps
- ✅ Files: workspace settings and the label schema at the workspace root ([§9](#9-cache-files--persistence))
- ❌ Does NOT modify child data directly

**Implementation**: See `backend/services/collection.py` which encapsulates all aggregation/distribution logic.

**Key rule**: Delegate to the lowest level where the information lives. Workspace coordinates but does NOT execute; Dataset executes and stores.

---

## 4. Atomicity and Encapsulation

**Principle**: Complete, self-contained operations. Whoever handles the information, encapsulates the behavior.

**Atomicity**:
```python
# ✅ Atomic operation: mark, update counters, save
def set_mark_reason(self, base: str, reason: Optional[str], manual_reason: str, *, auto: bool = False) -> bool:
    self.cache_data["marks"][base] = {"reason": reason, "auto": auto}
    self.rebuild_reason_counts()
    self.mark_cache_dirty()

# ❌ NO: scattered steps that can be forgotten
marks[base] = reason
# ... 50 lines later...
rebuild_counts()  # Easy to forget
```

**Behavior encapsulation**:
```python
# ✅ Dataset encapsulates complete sweep
def run_duplicate_sweep(self) -> int:
    count = self._compute_duplicates()
    self.mark_cache_dirty()
    self.mark_sweep_done('duplicates')
    return count

# ❌ NO: logic scattered in caller
count = compute_duplicates(dataset)
dataset.mark_cache_dirty()
dataset.mark_sweep_done('duplicates')
```

**Rules**:
- ✅ One operation = one method that does EVERYTHING
- ✅ Whoever produces data, validates and persists it
- ❌ DO NOT split logically atomic operations
- Reuse existing functionality. Don't repeat code that could introduce errors when a tested function already exists.

---

## 5. Clean Code: Functions with Purpose

**Principle**: Every function should add value. No trivial getters/setters. Each class is atomic and responsible for its own data.

**✅ Functions with logic**: Validate, transform, encapsulate.
**✅ Useful properties**: Derived calculations, complex aggregations.
**❌ NO**: Getters/setters that only do `return self.x` or `self.x = value`.

**Exception**: read-only properties that expose a `cache_data` slice (Principle 2) are allowed even when trivial, because they are the typed, read-only access to the single source of truth.

**Rule**: If the function doesn't validate, doesn't transform, and doesn't encapsulate logic → it's probably unnecessary.

We aim to keep any single file from growing too large, and move functionality into new objects or files when appropriate. We also avoid having too many files, so find a middle ground.

---

## 6. Configuration: Single Source of Truth

**All configuration in `config.py`**: user-facing settings, file names, paths, timeouts, and limits, especially any value that more than one module uses. A constant that tunes a single algorithm (such as the chessboard detection thresholds in `backend/utils/calibration.py`) may stay next to its code, named and documented, as long as it is defined only once.

```python
# ✅ Direct
from config import get_config
config = get_config()
self.size = config.chessboard_size

# ❌ DO NOT re-export
CHESSBOARD_SIZE = config.chessboard_size  # Unnecessary
```

**Rules**:
- ✅ Direct access via `config.property`
- ❌ DO NOT duplicate constants
- ❌ DO NOT re-export for "convenience"
- ✅ One `get_config()` per module, reuse the instance

**Examples in config.py**:
```python
@dataclass(frozen=True)
class AppConfig:  # authoritative field list lives in src/config.py::AppConfig
    default_dataset_dir: Path = Path("")
    chessboard_size: Tuple[int, int] = (7, 7)
    calibration_intrinsic_filename: str = "calibration_intrinsic.yaml"
    calibration_extrinsic_filename: str = "calibration_extrinsic.yaml"
    overlay_cache_limit: int = 24
    signature_scan_timer_interval_ms: int = 20

    # Progress task IDs (for consistent tracking)
    progress_task_detection: str = "calibration-detect"
    progress_task_signatures: str = "signature-scan"
    progress_task_quality: str = "quality-scan"
```

---

## 7. Fail Fast: None Checks & Error Handling

**Principle**: Validate at the start, fail fast, don't mask errors.

**Pattern**:
```python
def process_data(obj: Optional[Foo]) -> Result:
    # ✅ Validate at the start
    if obj is None:
        log_error("obj is None, cannot process")
        return Result.error()

    # ✅ Rest of the code assumes obj is valid
    return obj.compute()
```

**Rules**:
- ✅ None checks at the start of functions
- ✅ If something critical is None: log_error and return
- ✅ If it "shouldn't be None": let it crash (detects programming bugs)
- ❌ DO NOT fill code with `if obj is not None` on every use
- ❌ DO NOT mask errors with silent default values

---

## 8. YAML-Compatible Types

**Prefer serializable types**:
- ✅ `list` over `tuple` (YAML serializable)
- ✅ `dict` over custom classes
- ✅ Primitive types: str, int, float, bool
- ⚠️ Numpy matrices: only where necessary (calibration)

**Conversion at boundaries**:
- Memory: Set[str] (efficiency in lookups)
- YAML: List[str] (serializable)
- Conversion only through the `backend/utils/cache.py` helpers: `_normalize_dataset_entry()` (load), `serialize_dataset_entry()` (save), and `overrides_from_yaml()` / `overrides_to_yaml()` where another module needs it

---

## 9. Cache Files & Persistence

**Storage Layers**:
- Global app cache: `~/.config/multispectral_viewer/cache.yaml` (preferences and recently opened datasets)
- Workspace root: `.workspace_config.yaml` (workspace settings), `labels_config.yaml` (label schema of the workspace)
- Dataset level: `.image_labels.yaml` (marks, calibration flags), `.summary_cache.yaml` (stats, sweep_flags), `.labels_summary_cache.yaml` (label counts)
- Labels: `labels/{lwir,visible}/{base}.yaml` (one file per image and channel)
- Calibration: `calibration/*.yaml` (corners, image_sizes), `calibration_intrinsic.yaml`, `calibration_extrinsic.yaml` (clean, exportable)
- Calibration cache: `.calibration_errors_cached.yaml` (intrinsic per-view errors and stereo per-pair errors, hidden), `.calibration_report_cache.yaml` (plot data for the calibration report, hidden)
- Stereo alignment: `.stereo_alignment.yaml` (the active LWIR→visible alignment, written for external tools and never read back by the GUI)

**Separation principle**: Clean calibration files (exportable to other tools) vs hidden cache files (GUI/debug data).

**Dirty Tracking**: `session.mark_cache_dirty()` → `snapshot_cache_payload()` → async `write_cache_payload()`

---

## 10. Thread Safety & Concurrency

**Locks**:
- `_CACHE_WRITE_LOCK` (`cache_writer.py`): serializes disk writes
- `WorkspaceCacheCoordinator._lock`: protects the dirty_datasets set
- `progress_lock`: shared counters during sweeps

**Patterns**:
- Per-image calibration detection and the signature and quality scans run on QThreadPool-based controllers (`BaseQueueController`, `IndexedQueueController`). Per-image detection has its own pool (`ThreadPoolManager.calibration_pool`).
- A `ThreadPoolExecutor` runs the chessboard enhancers ([CALIBRATION.md](CALIBRATION.md)), the workspace scan, and the workspace sweeps. Some short bounded jobs also use one, such as the two channels of the intrinsic solve, the loading of corner files, and the workspace reset.
- `max_workers` sized by CPU cores and operation type (I/O vs CPU-bound), from `WorkerLimits` in `thread_pool_manager.py`
- DatasetSession: one instance per thread, NEVER shared
- `as_completed()` to process results as they arrive

**Progress Tracking**: two tqdm levels (one workspace bar plus one bar per dataset). Each dataset bar takes a free position from a fixed pool, so the bars do not overlap.

---

## 11. Sweep Ownership

**Principle**: Dataset executes sweeps on its own data, self-marks dirty and sweep_done.

**Pattern**: Workspace/Collection delegates → Dataset executes → Self-marks flags

**Handler Registry**: One DatasetHandler per path, persists in memory for reuse.

---

## 12. Code Cleanliness: No Legacy, No Cruft

**Principle**: Code should be current, not carry backward compatibility. Original functions should be modified to adapt to the new API; don't add wrappers that keep obsolete code alive and add extra code.

**❌ Remove**:
```python
# Legacy: combined dict for backwards compatibility
removed_by_reason = {}  # <-- Misleading "Legacy" if it's the current API

# Fallback to old scan_workspace for compatibility
results = scan_workspace()  # <-- There shouldn't be an "old" if it's the only version

# Keep complex properties for backward compatibility (will migrate in future)
@property  # <-- Migrate as soon as possible!
```

**✅ Do**:
```python
# Combine user and auto reasons for total count
removed_by_reason = {}  # <-- Clear description, no "Legacy"

results = scan_workspace()  # <-- No "fallback" if it's the only code

@property  # <-- No promises of "future migration"
def reason_counts(self) -> Dict[str, int]:
    return self.cache_data["reason_counts"]
```

**Rules**:
- ❌ NO dead code "just in case". If it's not used, remove it
- ✅ If something IS legacy and must be kept: document WHY and when it will be removed
- ✅ When updating code: remove ALL references to old format
- ✅ Comments that explain WHAT the code does

**Example**: when refactoring, remove compatibility with old formats.

---

## 13. Code Quality & Tools

**Optional tools**: `mypy src/`, `pylint src/`, `pycln src/`. `requirements.txt` installs `pycln` and `vulture`. mypy and pylint are not in it, so install them separately to use them.

**Coverage**: `./scripts/run_debug.sh` runs the app under coverage and accumulates the data in `.coverage_data/`. In `scripts/coverage/`, `coverage_report.sh` shows that data in the terminal, `coverage_html.sh` turns it into an HTML report, and `coverage_reset.sh` clears it. `./scripts/run_app_coverage.sh` is a separate usage-coverage run, kept per app version, that shows which code real use reaches. For test coverage, see [tests/README.md](../tests/README.md).

**Best Practices**:
- Imports at the top of the module. Two exceptions go inside the function that needs them: optional heavy dependencies (torch and the detection models) and imports that would otherwise create an import cycle
- Centralized logging (`log_debug`, `log_perf`), NO wrapper functions checking env vars
- Type annotations on function signatures
- Magic numbers → `config.py`, or a named constant next to the single algorithm that uses it (see section 6)

---

## 14. Quick Reference

| Task | Module | Location | Notes |
|------|--------|----------|-------|
| Load dataset | `dataset_session.py` | backend/services | `load()`, `load_collection()` |
| Nested dict access | `dict_helpers.py` | **common/** | `get_dict_path()`, `set_dict_path()` |
| Logging | `log_utils.py` | **common/** | `log_debug()`, `log_info()`, etc. |
| Timing | `timing.py` | **common/** | `@timed`, `get_timestamp()` |
| Scan workspace | `workspace_inspector.py` | backend/services | `scan_workspace()` |
| Parallel tasks | `thread_pool_manager.py` | backend/services | `get_thread_pool_manager()` |
| Cache write | `cache_writer.py` | backend/services | `write_cache_payload()` |
| Set↔List conversion | `cache.py` | **backend/utils/** | `_normalize_dataset_entry()`, `serialize_dataset_entry()`, `overrides_from_yaml()`, `overrides_to_yaml()` |
| YAML load/save | `yaml_utils.py` | **common/** | `load_yaml()`, `save_yaml()`, `get_metadata_fields()` |
| Handler registry | `handler_registry.py` | backend/services | `get_handler_registry()` |
| Delete reasons | `reasons.py` | **common/** | `REASON_*` constants |

---
