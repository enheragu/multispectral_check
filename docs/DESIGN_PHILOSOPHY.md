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
  - `provenance.py`: provenance stamps `{at, by, app_version, origin}` and the labeller name, the only source of who/when/how a value was set
  - `opencv_runtime.py`: `disable_opencl()`, the process-wide OpenCV setup every entry point applies before cv2 is imported ([§10](#10-thread-safety--concurrency))

**Rule**: `common/` holds modules with no Qt widgets and no imports from `backend` or `frontend` (`tests/test_layering.py` checks both), so any layer can use them, whichever uses them today. A module there that needs the GUI takes it as a callback, such as the crash dialog that `crash_reporter` calls. Code that depends on backend services goes in `backend/utils/`.

**One owner per rule**: each rule that several paths need (GUI, workspace worker, CLI) lives in one backend module, and every path calls it. Do not re-implement a rule next to its caller:
- `backend/dataset_layout.py`: what is a dataset, a collection or a reserved folder name, the one walk that lists the datasets below a folder (any depth; a dataset with child datasets is a collection), and the `<child>/<base>` names of a collection.
- `backend/services/workspace_inspector.py::scan_workspace`: the one workspace scan, for the workspace table, the export dialog and the sweep log. The table's scan reads only the cached label totals (`derive_labels=False`) and fills the others in the background.
- `backend/services/summary_derivation.py::derive_stats`: the mark and calibration counts of a dataset or collection, for the viewer's stats panel, the workspace table and `.summary_cache.yaml`.
- `backend/services/handler_registry.py`: the one `DatasetHandler` of each dataset (`get_or_create`), whose save status the viewer shows and the workspace table follows.
- `backend/services/calibration/outlier_rejection.py`: what is a calibration outlier (each rejection round of both solves, and the red errors of the outliers dialog, the overlays and the outliers log) and when a solve's result is unreliable.
- `backend/services/calibration/calibration_resolver.py`: which calibration a dataset uses (own → nearest collection → workspace default, as a whole from one source), and the only parser of the calibration files ([CALIBRATION.md](CALIBRATION.md#calibration-source)).
- `backend/dataset_loader.py::read_image_file`, reached through the image source's `read_image`: every image read ignores the EXIF orientation, so pixel coordinates (corners, boxes, sizes) are in the stored frame everywhere, as in the viewer.
- `backend/services/labels/bbox_transform.py`: box geometry (IoU, edges, corners) and `DisplayMapping`, the one mapping between the stored frame and the frame the viewer shows, for drawing, hit-testing and editing labels.
- `backend/services/labels/label_service.py`: every label change and every suggestion review, for the GUI and the CLI.
- `backend/services/labels/suggestion_store.py`: the only code that knows the suggestion files and the autolabel run registry ([§9](#9-cache-files--persistence)).
- `backend/services/labels/autolabel_runner.py`: the batch autolabel loop (scope, per-dataset lock, per-image errors, cancel), shared by *Run labelling on dataset…* and `scripts/autolabel_cli.py`, and its attributes-only loop (*Suggest attributes for labels…*, `--attributes-only`).
- `backend/services/labels/detection/attribute_model.py`: the attribute model (SigLIP 2) that classifies box crops into attribute options; what is kept (`suggest` rules, empty attributes only) is decided in `LabelService`.
- `common/compute_device.py`: whether the models can use CUDA and why not, for the GUI warning, the CLI refusal and the problem report.
- `backend/utils/cli.py`: what every command-line tool shares (targets, options, lock skips, Ctrl+C, exit codes, log file); a `scripts/*_cli.py` only adds its own arguments and per-dataset work.
- `common/provenance.py`: every provenance stamp (labels, autolabel runs, marks, delete records, calibration candidates, corner files, solves, exports).
- `backend/services/dataset_lock.py`: which process may write a dataset ([§10](#10-thread-safety--concurrency)).

**Type Safety**: Backend has stricter type checking (mypy.ini). Frontend is more permissive due to Qt complexity.

---

## 2. Single Source of Truth: cache_data

**Problem**: Distributed state caused inconsistencies, O(n) conversions on every access.

**Solution**: `cache_data` dict is the only mutable source of truth. The sections of a dataset entry are defined once, in `backend/utils/cache.py::empty_dataset_entry()`: the shape `normalize_dataset_entry()` gives every loaded file (marks, reason_counts, calibration, extrinsic_errors, overrides, note, archived, total_pairs, sweep_flags with one flag per `SWEEP_TYPES`). `viewer_state.py::_empty_cache_data()` adds the runtime-only fields (reproj_errors and the `_`-prefixed ones). Read them there, and do not duplicate them:
```python
cache_data = {
    "marks": {},           # Dict[str, Dict] - base → {reason: str, auto: bool, provenance: stamp}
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
    provenance: {at: '2026-12-01T12:10:00+01:00', by: alice@lab, app_version: 0.12.0, origin: 'sweep:duplicates'}
  base_002:
    reason: blurry
    auto: false
    provenance: {at: ..., by: ..., app_version: ..., origin: manual}
```

**Rules**:
- Properties are **read-only views** computed from cache_data
- To modify: change `cache_data`, NEVER through properties. `ViewerState` is the **only writer** of `marks`, `overrides` and `calibration` (calibration entries change through the pure transitions of `calibration/calibration_entries.py`), with `backend/utils/cache.py` at the YAML boundary; `tests/test_single_write_point.py` enforces it
- Marks: an automatic mark never replaces an existing mark, and a manual one replaces any. Removing one image's mark by hand records an override, so later sweeps skip that image; a bulk untag is a reset and records none
- **Set↔List conversion only through `backend/utils/cache.py`**: `normalize_dataset_entry()` (List→Set on load) and `serialize_dataset_entry()` (Set→List on save), built on `overrides_from_yaml()` and `overrides_to_yaml()`. Code that converts elsewhere (such as the dataset entry kept in the global cache) calls these helpers.
- mypy flags an assignment to a read-only property. It does not catch in-place changes to the dict or set that a property returns.

---

## 3. Data Ownership: Who produces, manages

**Hierarchy**: Workspace (aggregates) → Collection (aggregates) → Dataset (produces)

**Dataset** (low level):
- ✅ Produces and stores: marks (with embedded auto flag), calibration corners and results, labels, sweep_flags
- ✅ Files: the dataset-level files listed in [§9](#9-cache-files--persistence)

**Collection** (mid level):
- ✅ Aggregates child data with namespacing (`child/base`), entries verbatim (overrides and fields it does not know included)
- ✅ Distributes changes back to children
- ✅ May hold the calibration solved at its root, which its datasets inherit (`calibration_resolver`)
- ❌ Does NOT have its own cache, does NOT produce marks or labels

**Workspace** (high level):
- ✅ Unified view, coordinates sweeps; its datasets are `dataset_layout.discover_workspace()`'s, at any depth
- ✅ Files: workspace settings (with the default calibration) and the label schema at the workspace root ([§9](#9-cache-files--persistence))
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
- Conversion only through the `backend/utils/cache.py` helpers: `normalize_dataset_entry()` (load), `serialize_dataset_entry()` (save), and `overrides_from_yaml()` / `overrides_to_yaml()` where another module needs it
- Round trip: load and save keep every key they do not know (fields written by a newer version), in the entries and in each mark and calibration entry. Only the obsolete keys of very old files are dropped

---

## 9. Cache Files & Persistence

**Storage Layers**:
- Global app cache: `~/.config/multispectral_viewer/cache.yaml` (preferences and recently opened datasets)
- Workspace root: `.workspace_config.yaml` (workspace settings), `labels_config.yaml` (label schema of the workspace)
- Dataset level: `.image_labels.yaml` (marks, calibration flags), `.summary_cache.yaml` (stats, sweep_flags), `.labels_summary_cache.yaml` (label counts)
- Labels: `labels/{lwir,visible}/{base}.yaml` (one file per image and channel, only labels a person validated: `reviewed` or `manual`), `labels/suggestions/{base}.yaml` (the detector suggestions of one image, both channels in one file: never per-channel folders, so the folder cannot look like a dataset; `suggestions` is also a reserved name), `labels/autolabel_runs.yaml` (the autolabel run registry, outside `suggestions/` so clearing the suggestions never removes a run that a label cites)
- Calibration: `calibration/*.yaml` (corners, image_sizes), `calibration_intrinsic.yaml`, `calibration_extrinsic.yaml` (clean, exportable)
- Calibration cache: `.calibration_errors_cached.yaml` (intrinsic per-view errors and stereo per-pair errors, hidden), `.calibration_report_cache.yaml` (plot data for the calibration report, hidden)
- Stereo alignment: `.stereo_alignment.yaml` (the active LWIR→visible alignment, written for external tools and never read back by the GUI; at a collection root only while every child resolves to the same calibration; `generated` stamp and the `calibration` record, as `.export_info.yaml`)
- Concurrency: `.dataset.lock` (the per-dataset lock file, [§10](#10-thread-safety--concurrency); permanent, emptied when the dataset is free, so the folder's mtime does not change on every open), `.image_labels.yaml.conflict-<time>[-n]` (hidden copy of a save refused because the file changed on disk; never read back)

**Atomic writes**: `save_yaml()` writes to a hidden `.<name>.<pid>.<thread>.tmp` file in the same folder, fsyncs it and renames it onto the target, so a reader never sees a partial file and a crash leaves the previous version. Every YAML write goes through it. It returns whether the file was written, and every caller checks it (as for `copy_yaml()` and `save_corners()`; `tests/test_write_contract.py` fails on a call that drops the result): a write that failed is never reported as saved, and nothing that depends on it (a delete record, the corner files of a cache save, a child's calibration files after a collection solve) goes ahead. A file that cannot be read, or whose sections have the wrong type, is never taken as empty and written over.

**Write only on change**: opening a dataset or collection writes nothing unless loading changed its state, and a collection saves only the children whose entry differs from their file. Derived files (summary cache, `.stereo_alignment.yaml`) are rewritten only when their content changed, compared without the write metadata (`yaml_utils.without_metadata()`). Browsing never rewrites files that another machine may have open.

**Separation principle**: Clean calibration files (exportable to other tools) vs hidden cache files (GUI/debug data).

**Dirty Tracking**: `session.mark_cache_dirty()` → `snapshot_cache_payload()` → async `write_cache_payload()`. A collection saves through `DatasetSession.distribute_to_children()` instead: each child writes its own cache, and conflicts are reported from the returned save outcomes.

**Provenance**: every value set by a person, a sweep, a detector or a tool carries a stamp from `common/provenance.py`, `{at, by, app_version, origin}`: a local time with UTC offset, the labeller name or `user@host`, the app version, and `origin` (`manual`, `detector`, `propagation`, `attribute-model`, `cli`, or `sweep:<name>`, such as `sweep:duplicates` or `sweep:chessboard`). It is on each label (`provenance.created`, `provenance.modified`, and `provenance.suggestion`: a self-contained copy of the suggestion it came from, with its run id, model `model`/`model_id`/`model_revision`/`runtime` (the run record in `autolabel_runs.yaml` holds the same values as `model: {key, id, revision, runtime}`), schema `config`, score, phrase, `generated` and `review`), and `provenance.attributes` when the attribute model suggested some of its values (the model `{key, id, revision, runtime}`, each value it suggested with its probability, and when; an autolabel run records the same model as `attributes`), on the label file header (`app_version`, `schema_version`, `last_updated`), on each autolabel run, on each mark, delete record (`deleted`, plus the mark it removed), calibration entry (`provenance.candidate`, `.detection`, `.outlier.<channel>`) and corner file, and on the calibration files (`provenance`; the extrinsic also records `intrinsic_ref`, the intrinsic file it was solved with). Data written before provenance existed keeps none: dates are never invented, and a missing stamp counts as automatic (`is_manual()`). Versions before 0.12.0 do not know these fields and remove them if they save the file, so every machine that opens the dataset must be updated first.

**Labels** are not in `cache_data`: every label change is written at once through `LabelService` → `LabelStorage`, whose read cache is checked against the file's stamp. Label writes hold the file's process-wide lock (`yaml_utils.file_lock`, shared with the suggestion files), and a background job that changes labels reads, changes and writes under it (`LabelStorage.update`), so a person's change made meanwhile is kept. A label file that cannot be read raises on every access and is never overwritten. Detector output never goes into a label file: it is stored as suggestions (`SuggestionStore`), and a person's accept turns one into a `reviewed` label through one transition (`LabelService._promote`). A suggestion or registry file that cannot be read is never overwritten either.

---

## 10. Thread Safety & Concurrency

**Locks**:
- `_CACHE_WRITE_LOCK` (`cache_writer.py`): serializes disk writes
- `WorkspaceCacheCoordinator._lock`: protects the dirty_datasets set
- `progress_lock`: shared counters during sweeps
- **Between processes**: `dataset_lock.py`, an exclusive `flock` on each dataset's `.dataset.lock`, with the holder (tool, pid, host, user, app version, start time) written into the file. It is reentrant within a process, taken in `DatasetSession.load()`/`load_collection()` (a collection locks every child, all or nothing) and in the batch runners (autolabel, chessboard detection, workspace operations), which skip and report the datasets they cannot lock. The kernel releases it when the process dies; a holder from another host (a copied file) is refused unless taken over explicitly. Local disks only
- **Stamp rule**: a dataset cache file is saved only if its stamp (inode, mtime, size) is still the one its holder read, or this process's own last write of it (`cache_service.save_dataset_cache_file`). Otherwise the file is kept, the save goes to a conflict copy, and that holder saves nothing more until it reads the file again. A label file's read cache is checked against its stamp in the same way, so a file another program rewrote is read again before the next change

**Patterns**:
- Per-image calibration detection and the signature and quality scans run on QThreadPool-based controllers (`BaseQueueController` subclasses). The signature and quality scans share `PairChannelTask`/`PairChannelController` (`backend/services/pair_channel_task.py`), which classify a failed image vs a crash once; each subclass only computes one channel's result. Their GUI managers share the sweep tracking (pending/failed images, progress, cancellation, end of the sweep) in `PairSweepManager` (`backend/services/pair_sweep_manager.py`); each manager only applies its results and says what the end of its sweep does. Per-image detection has its own pool (`ThreadPoolManager.calibration_pool`).
- A `ThreadPoolExecutor` runs the chessboard enhancers ([CALIBRATION.md](CALIBRATION.md)), the workspace scan, and the workspace sweeps. Some short bounded jobs also use one, such as the two channels of the intrinsic solve, the loading of corner files, and the workspace reset.
- `max_workers` sized by CPU cores and operation type (I/O vs CPU-bound), from `WorkerLimits` in `worker_limits.py` (Qt-free, shared with the CLIs)
- DatasetSession: one instance per thread, NEVER shared
- `as_completed()` to process results as they arrive
- A background task reaches the GUI only through Qt signals of an object that lives on the GUI thread (`QTimer.singleShot` from a pool thread never fires: that thread has no event loop). GUI-only objects (`QPixmap`, widgets) are never built in workers
- Cancellation: a cancelled task stops between its stages (the chessboard detection checks its cancel event between stages, `DetectionCancelled`). The viewer's close cancels its tasks (the controllers' queues, the solvers, the sweeps and labelling run, and the runnables it keeps in `_background_jobs`; its cancel handlers are not the list, since `CancelController.clear()` drops them while a task runs on) and then waits for its pools with no time cap, so no task runs on into interpreter shutdown, where Python refuses new `ThreadPoolExecutor` work. A long task must therefore be cancellable; only short ones (the workspace scan, a cache write) are waited for as they are
- `BaseQueueController` starts at most one task per key: a forced re-run of a running key waits in the queue, and a cancelled task that finishes late only removes itself from the running set (after `cancel_all()` a cancelled task may still be finishing while the newer one of its key runs)

**OpenCV runs on the CPU only**: OpenCL (OpenCV's transparent GPU path) is off for the whole process. `common/opencv_runtime.py::disable_opencl()` sets `OPENCV_OPENCL_RUNTIME=disabled` before cv2 is first imported, and every entry point calls it first: `main.py`, the CLIs (by importing `backend/utils/cli.py` before anything else), `scripts/docs/capture_screenshots.py` and `tests/conftest.py`. `cv2.ocl.setUseOpenCL(False)` is not enough: it only applies to the calling thread. Two reasons. The GPU belongs to other jobs (a training, the labelling detector), and with OpenCL on, `findChessboardCornersSB` copied a crop of a larger image to the device and back as a buffer that ran past the end of the image, corrupting the heap (a rare crash during the chessboard search). As a second guard, the SB detectors only get contiguous images (`_sb_input` in `backend/utils/calibration.py`).

**Progress Tracking**: two tqdm levels (one workspace bar plus one bar per dataset). Each dataset bar takes a free position from a fixed pool, so the bars do not overlap.

---

## 11. Sweep Ownership

**Principle**: Dataset executes sweeps on its own data, self-marks dirty and sweep_done.

**Pattern**: Workspace/Collection delegates → Dataset executes → Self-marks flags

**Sweep flags**: `DatasetSession.mark_sweep_done()` is the one place a sweep is recorded. A dataset records it only when every image went through and it has pairs. An open collection keeps each child's own flags (`Collection.record_sweep_done()`, written by `distribute_to_children()`): each child gone through whole gets the flag. The collection shows a sweep done when every child with pairs has it, and the workspace table derives the collection row by the same rule (`DatasetStats.combine()`).

**Handler Registry**: One DatasetHandler per path, persists in memory for reuse.

**Pending improvement**: the workspace sweeps and the workspace reset run in the background worker, but the workspace untag, delete and restore by reason still run on the UI thread. Moving them to the worker changes the UX (the open dataset is closed and reopened while they run) and is left for later.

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
| Set↔List conversion | `cache.py` | **backend/utils/** | `normalize_dataset_entry()`, `serialize_dataset_entry()`, `overrides_from_yaml()`, `overrides_to_yaml()` |
| YAML load/save | `yaml_utils.py` | **common/** | `load_yaml()`, `save_yaml()` (atomic), `get_metadata_fields()`, `without_metadata()` (rewrite only when the content changed) |
| Handler registry | `handler_registry.py` | backend/services | `get_handler_registry()` |
| Delete reasons | `reasons.py` | **common/** | `REASON_*` constants |
| Datasets, collections, reserved names | `dataset_layout.py` | **backend/** | `is_dataset_dir()`, `iter_dataset_dirs()`, `discover_workspace()`, `namespaced_base()`, `split_namespaced_base()` |
| Read an image | `dataset_loader.py` | **backend/** | the source's `read_image()` (`DatasetLoader`, `Collection`); `read_image_file()` for files outside a dataset. EXIF orientation ignored |
| Mark and calibration writes | `viewer_state.py`, `calibration_entries.py` | backend/services | `set_mark_reason()`, `apply_auto_marks()`, `remove_marks()`; calibration entry transitions. The only writers |
| Which calibration a dataset uses | `calibration_resolver.py` | backend/services/calibration | `resolve_calibration()`, `load_calibration()`; `CalibrationResolution.record()` for derived outputs |
| Pixel mapping between the channels | `channel_projection.py` | backend/services/calibration | `StereoGeometry.homography()` (plane at a depth), `ChannelProjection.project_box()` (a box through both lenses' distortion), `undistort_box()` (a box on the export's undistorted image); the viewer (alignment, projected labels), the export and `.stereo_alignment.yaml` all take it from here |
| Dataset lock | `dataset_lock.py` | backend/services | `acquire()`, `acquire_or_skip()`; `DatasetSession.load()` takes it |
| Dataset cache save (stamp rule) | `cache_service.py` | backend/services | `load_dataset_cache_file()`, `save_dataset_cache_file()` |
| Box geometry, display mapping | `bbox_transform.py` | backend/services/labels | `bbox_iou()`, `bbox_touches_edge()`, `DisplayMapping`, `map_box()` (a box through any pixel mapping) |
| Label changes | `label_service.py` | backend/services/labels | `LabelService` (one per app session, id-addressed API) |
| Suggestions and review | `label_service.py` | backend/services/labels | `suggest()` under `begin_run()`/`end_run()`, `accept()`, `accept_edited()`, `reject()`, `clear_suggestions()`, `is_outdated()`, `prune_runs()` |
| Attribute suggestions | `label_service.py`, `detection/attribute_model.py` | backend/services/labels | `set_attribute_model()`, `suggest()` (with the boxes), `suggest_label_attributes()` (labels already there); `LabelConfig.suggested_attributes()` |
| Suggestion files, run registry | `suggestion_store.py` | backend/services/labels | `SuggestionStore` (written only through `LabelService`; the label summary reads its `review_counts()`) |
| Batch autolabel (GUI and CLI) | `autolabel_runner.py` | backend/services/labels | `plan_autolabel()` (read-only), `run_autolabel()`; attributes only: `plan_label_attributes()`, `run_label_attributes()` |
| Provenance stamps | `provenance.py` | **common/** | `stamp()`, `sweep_origin()`, `set_labeller()`, `is_manual()`, `now_iso()` |
| Command-line tools | `cli.py` | **backend/utils/** | `build_parser()`, `configure()`, `resolve_targets()`, `cancel_event()`, `exit_code()`, `run()` |
| Worker counts | `worker_limits.py` | backend/services | `WorkerLimits.calculate()` (Qt-free, shared with the CLIs) |

---
