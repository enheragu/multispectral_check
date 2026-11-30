# Test suite

Integration and unit tests for critical behavior, mostly in the backend, meant as a **regression reference**
when making changes. The tests exercise real modules (not simulations) and run headless.

## Layout

- A single flat `tests/` directory. `conftest.py` holds the shared fixtures.
- `pytest.ini` sets `testpaths = tests` and `pythonpath = src`, so `pytest` works
  from the repo root with no extra environment. The GUI tests run under the `offscreen` Qt
  platform (set by `scripts/run_tests.sh`).

## Running

```bash
# Recommended: handles venv + offscreen Qt + PYTHONPATH
./scripts/run_tests.sh                 # fast run
./scripts/run_tests.sh --cov           # + coverage (term + htmlcov/index.html)

# Or directly, with the venv active (Qt uses the offscreen platform unless QT_QPA_PLATFORM is set):
pytest
pytest tests/test_quality_sweep.py -v
```

Coverage is **opt-in**. It instruments every line and breaks `pdb`, so it is off by
default. `--cov` measures the test run only. Coverage of the running app is a separate
tool (`docs/DESIGN_PHILOSOPHY.md`, §13).

## What is covered

| Area | Test files |
|---|---|
| Dataset and collection detection | `test_dataset_detection.py` |
| Navigation and filters | `test_navigation.py` (prev/next in datasets and collections), `test_filter_controller.py` (per-reason filter predicate, "Delete (pattern)" in the menu and in the real viewer) |
| Cache as single source of truth | `test_cache_integrity.py` (read-only properties, sweep-flag persistence), `test_collection_sweep_propagation.py` (sweep flags reach every child), `test_workspace_signature.py` (workspace table tracks the dataset cache file), `test_workspace_pair_count.py` (pair count of a never-opened dataset) |
| Marks, counters, and stats | `test_tagging_shortcuts.py` (delete-reason shortcuts in `common.reasons`), `test_stats_table_updates.py` (reason counters, marked counts, calibration stats), `test_dict_helpers.py` (collection stat aggregation keeps booleans) |
| Delete and restore | `test_delete_restore.py` (loader file moves), `test_session_delete_restore.py` (session flow and mark reinstatement), `test_archive_snapshot.py` (archived entries are deep copies), `test_restore_by_reason.py` (restore of one delete reason in the loader, the session, and the Workspace menu; workspace delete by reason keeps the other tags), `test_clear_empty_datasets.py` (a dataset with only trashed pairs is not deleted as empty), `test_fully_trashed_restore.py` (a dataset with every pair in the trash loads and is restored from the Dataset and Workspace menus), `test_collection_restore.py` (Dataset menu restore with a collection open), `test_delete_by_reason_archive.py` ("Delete <reason> images" archives like "Delete selected pairs"), `test_restore_messages.py` (singular and plural restore messages), `test_save_status_messages.py` (singular and plural move messages; the save status of the open dataset is shown once after reopening it) |
| Menus and shortcuts | `test_reason_menus_and_shortcuts.py` (Pattern match entries in the per-reason submenus, Ctrl+Shift+R, **Run labelling on dataset…** with a collection), `test_workspace_start_screen.py` (start screen until a workspace is opened, no scan of the fallback folder) |
| Workspace operations and the open dataset | `test_workspace_writes_viewer.py` (real viewer: the open dataset or collection is saved before and read again after workspace sweeps, untag, delete, restore, reset, and notes; the sweep reaches every dataset; a failing sweep still ends), `test_pattern_sweep_runnable.py` (the Dataset menu pattern sweep runs). `viewer_harness.py` is not a test: it opens the real viewer with HOME and the global cache in the test's temporary folder |
| Recent entries | `test_recent_format.py` (labels of recent datasets and collections in `cache_service`) |
| Data ownership | `test_data_ownership.py` (see *Known gaps*) |
| Quality sweep | `test_quality_sweep.py` (blur and motion sweep: scheduling, thresholds, auto-marking) |
| Chessboard detection and calibration solves | `test_calibration_synthetic.py` (synthetic board: every detection path, OpenCV corner layouts, flags passed by keyword, per-channel error isolation, intrinsic and extrinsic solves, outlier rejection in the intrinsic solve, unreliable stereo result) |
| Outlier rejection | `test_outlier_rejection.py` (shared threshold: floor, ceiling, MAD band; when a result is flagged unreliable) |
| Calibration view selection | `test_view_selection.py` (direct views first, coverage spread, cap, determinism) |
| Calibration and stereo geometry | `test_calibration_geometry.py` (Euler angles, field of view, Brown-Conrady distortion), `test_stereo_geometry.py` (field of view and auto-parallax), `test_parallax_calibration_sync.py` (parallax kept for the same calibration, recomputed for another one), `test_corner_transform.py` (corner transforms of the stereo alignment) |
| Calibration report values | `test_extrinsic_render.py` (square size, translation, baseline, and Euler text shared by the report panel and its PDF export) |
| Export | `test_export.py` (images marked for deletion are not exported, provenance records the parallax applied to each dataset), `test_label_export.py` (bbox crop re-normalization and label assembly) |
| Labels | `test_labels.py` (`LabelStorage` persistence), `test_label_types.py` (annotation model) |
| Crash reporting and logging | `test_crash_reporter.py` (crash and report bundles, installed library versions and differences from the lock, dangling log link, previous session log in the report, one bundle per repeated failure, Ctrl+C is not a crash, crash dialog on the GUI thread for worker exceptions, unclean previous session detection, log-file sink), `test_help_menu.py` (**Report a problem…** entry in the Help menu), `test_log_utils.py` (timestamp format) |
| Layering | `test_layering.py` (no `frontend` or `PyQt6.QtWidgets` imports in `src/backend`) |
| Worker limits | `test_worker_limits.py` (`WorkerLimits.calculate`) |

## Known gaps (good next targets)

- The extracted geometry helpers have tests (`test_calibration_geometry.py`,
  `test_stereo_geometry.py`). The display-to-original coordinate transforms in
  `image_viewer.py` (`_transform_display_to_original_coords`, `_redistort_points`,
  `_transform_original_to_display_coords`) still live in the widget and have none (`AUDIT.md`, section 4).
- `test_data_ownership.py` writes files and checks them itself, without calling app code, so the
  data-ownership layout has no real test.
- No tests yet for the duplicate (signature) and pattern sweeps, the workspace batch sweeps
  (`batch_operations.py`), the cache writers (`cache_writer.py`, `cache_flush_coordinator.py`),
  the label service and the auto-labeling detectors (`labels/label_service.py`, `labels/detection/`),
  or the image alignment functions of `stereo_alignment.py` (`align_*`).

## Conventions

- Test real behavior, not a reimplementation of it. A test that simulates the
  logic it claims to check is worse than no test (it can pass while the code is broken).
- `@pytest.mark.skip` is for a real test that cannot run in some environment
  (missing or flaky dependency), not a placeholder for unwritten tests. Track
  those in `TODO.md` instead.
