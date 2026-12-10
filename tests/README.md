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
| Dataset and collection detection | `test_dataset_detection.py`, `test_dataset_layout.py` (the one set of dataset, collection and reserved-name rules), `test_labelled_dataset_detection.py` (a dataset's `labels/` folder is not a child dataset), `test_collection_nested.py` (child keys and bases with `/`), `test_open_datasets.py` (side-effect-free enumeration for the CLIs), `test_workspace_layout.py` (one workspace enumeration for both scanners, nested datasets), `test_characterization_workspace_scan.py`, `test_characterization_dataset_loader.py` (image listing, path resolution, trash moves) |
| Navigation and filters | `test_navigation.py` (prev/next in datasets and collections), `test_filter_controller.py` (per-reason filter predicate, "Delete (pattern)" in the menu and in the real viewer), `test_collection_calibration_and_filter.py` (calibration queue and filter with a collection open) |
| Cache as single source of truth | `test_cache_integrity.py` (read-only properties, sweep-flag persistence), `test_collection_sweep_propagation.py` (sweep flags reach every child), `test_workspace_signature.py` (workspace table tracks the dataset files), `test_workspace_pair_count.py` (pair count of a never-opened dataset), `test_dataset_cache_roundtrip.py` (load and save keep unknown fields), `test_collection_verbatim.py` (a collection carries its children's entries verbatim), `test_open_no_rewrite.py` (opening rewrites nothing unless loading changed the state), `test_yaml_utils.py` (atomic `save_yaml`, strict `load_yaml`) |
| Global app cache | `test_global_cache.py` (only recents and preferences), `test_global_cache_isolation.py` (workspace operations never touch it), `test_legacy_config_dir.py` (old config folder copied), `test_test_isolation.py` (every test runs with its own HOME) |
| Marks, counters, and stats | `test_tagging_shortcuts.py` (delete-reason shortcuts in `common.reasons`), `test_stats_table_updates.py` (reason counters, marked counts, calibration stats), `test_dict_helpers.py` (collection stat aggregation keeps booleans), `test_marks_write_point.py` (the one write rule for marks; single-image untag is remembered, bulk untag is a reset), `test_single_write_point.py` (static guard: `ViewerState` is the only writer of marks, overrides and calibration entries), `test_characterization_marks_calibration.py`, `test_metadata_display.py` (metadata shown as written), `test_stats_panel_width.py` |
| Delete and restore | `test_delete_restore.py` (loader file moves), `test_session_delete_restore.py` (session flow and mark reinstatement), `test_archive_snapshot.py` (archived entries are deep copies), `test_restore_by_reason.py` (restore of one delete reason in the loader, the session, and the Workspace menu; workspace delete by reason keeps the other tags), `test_clear_empty_datasets.py` (a dataset with only trashed pairs is not deleted as empty), `test_fully_trashed_restore.py` (a dataset with every pair in the trash loads and is restored from the Dataset and Workspace menus), `test_collection_restore.py` (Dataset menu restore with a collection open; reset says it is per dataset), `test_delete_by_reason_archive.py` ("Delete <reason> images" archives like "Delete selected pairs"), `test_delete_reason_source.py` (each delete record keeps its own mark's reason and source), `test_restore_messages.py` (singular and plural restore messages), `test_save_status_messages.py` (singular and plural move messages; the save status of the open dataset is shown once after reopening it) |
| Menus and shortcuts | `test_reason_menus_and_shortcuts.py` (Pattern match entries in the per-reason submenus, Ctrl+Shift+R, **Run labelling on dataset…** with a collection), `test_workspace_start_screen.py` (start screen until a workspace is opened, no scan of the fallback folder) |
| Workspace operations and the open dataset | `test_workspace_writes_viewer.py` (real viewer: the open dataset or collection is saved before and read again after workspace sweeps, untag, delete, restore, reset, and notes; the sweep reaches every dataset; a failing sweep still ends), `test_write_dataset.py` (the one headless lock-operate-save step of every workspace write, and its skip report). `viewer_harness.py` is not a test: it opens the real viewer with HOME and the global cache in the test's temporary folder |
| Concurrent use | `test_dataset_lock.py` (the per-dataset lock against a real second process), `test_session_lock.py` (a session locks what it loads), `test_viewer_dataset_in_use.py` ("Dataset in use" dialog: wait, cancel, take over), `test_disk_change_guard.py` (a save never replaces a file changed on disk; conflict copy). `lock_helpers.py` is not a test: it holds locks from another process |
| Sweeps | `test_duplicate_sweep.py` (duplicate sweep on datasets and collections, out-of-order results, honest completion), `test_batch_sweeps.py` (sweeps through the workspace batch runner), `test_quality_sweep.py` (blur/motion thresholds and auto-marking), `test_quality_parity.py` (one blur/motion sweep for the GUI and the workspace), `test_pattern_sweep_runnable.py` (the Dataset menu pattern sweep runs), `test_pattern_sweep_parity.py` (one pattern sweep for the GUI and the workspace), `test_pair_channel_task.py` (failed image vs crash), `test_task_sources.py` (per-base tasks read through their source), `test_session_image_source.py` (one image source, one sweep completion shape), `test_characterization_sweeps.py`, `test_progress_reporter.py` (backend progress and nested bars) |
| Images | `test_image_access.py` (image read and size through the loader, the collection and the session; EXIF orientation ignored) |
| Chessboard detection and calibration solves | `test_calibration_synthetic.py` (synthetic board: every detection path, OpenCV corner layouts, flags passed by keyword, per-channel error isolation, intrinsic and extrinsic solves, outlier rejection in the intrinsic solve, unreliable stereo result), `test_chessboard_batch.py` (headless detection over a dataset: eligible images, skips, cancel, locked datasets), `test_detect_chessboards_cli.py` (the chessboard command: workspace and collection targets, a second Ctrl+C, dry run, exit codes 1, 2 and 3). `chessboard_helpers.py` is not a test: it draws synthetic boards |
| Calibration candidates and corner files | `test_calibration_entries.py` (pure entry transitions shared by the GUI and the CLIs), `test_calibration_write_point.py` (manual exclusions survive a rerun, outlier selection creates no candidate), `test_bottom_up_corners.py` (corner files reconciled with the entries on open), `test_corner_files.py` (corner files belong to one dataset), `test_characterization_calibration_flows.py` |
| Calibration source | `test_calibration_resolver.py` (own, collection, workspace default; one level, never mixed; broken levels), `test_calibration_workspace_root.py` (every caller resolves against the same root), `test_session_calibration_source.py` (session, solvers and viewer apply the resolution; extrinsic refused on inherited intrinsics), `test_calibration_report_inherited.py` (report header and charts of an inherited, broken or imported calibration), `test_import_calibration.py` (an import replaces the whole calibration; incomplete files refused), `test_workspace_config.py` (workspace settings file) |
| Outlier rejection | `test_outlier_rejection.py` (shared threshold: floor, ceiling, MAD band; when a result is flagged unreliable) |
| Calibration view selection | `test_view_selection.py` (direct views first, coverage spread, cap, determinism) |
| Calibration and stereo geometry | `test_calibration_geometry.py` (Euler angles, field of view, Brown-Conrady distortion), `test_stereo_geometry.py` (homography of a plane: exact on it in both directions, inverses, fine-tuning offset), `test_channel_projection.py` (viewer alignment, projected labels, export and `.stereo_alignment.yaml` take the same homography; projected boxes through both lenses' distortion; exported boxes undistorted and cropped with their image), `test_parallax_calibration_sync.py` (fine-tuning offset kept for the same calibration, reset for another one), `test_corner_transform.py` (corner transforms of the stereo alignment), `test_stereo_alignment_record.py` (`.stereo_alignment.yaml` records the calibration; collection-root rule) |
| Calibration report values | `test_extrinsic_render.py` (square size, translation, baseline, and Euler text shared by the report panel and its PDF export) |
| Export | `test_export.py` (images marked for deletion are not exported, provenance records the parallax applied to each dataset), `test_export_calibration_record.py` (each dataset's calibration is applied and recorded), `test_label_export.py` (bbox crop re-normalization, label assembly, and the exported label files), `test_characterization_export_labels.py` |
| Labels | `test_labels.py` (`LabelStorage` persistence), `test_label_types.py` (labels, suggestions and run records round-trip; the label file header; detection metadata of 0.11.2 files moved to provenance; label schema resolution and phrase rules), `test_label_service.py` (the session-wide labels facade: id-addressed changes, provenance stamps, suggestions and their review: covered, remembered rejections, accept and reject races), `test_characterization_label_service.py`, `test_characterization_label_files.py`, `test_label_summary.py` (one cache-then-derive path of label summaries), `test_bbox_geometry.py` (box geometry helpers), `test_display_mapping.py` (stored ↔ displayed box coordinates), `test_attribute_propagation.py` (fills only empty attributes, flags contradictions), `test_label_edit_dialog.py` (fields from the schema, attributes can be removed), `test_label_gui_flows.py` and `test_characterization_label_gui.py` (labelling in the real viewer, aligned and undistorted views), `test_label_report_dialog.py` (the Review table of the suggestions per class, in the dialog and the PDF) |
| Detectors and automatic labelling | `test_grounding_dino_prompts.py` (prompt building and box → phrase assignment), `test_auto_detect_thresholds.py` (per-class minimum confidence), `test_ensemble_detector.py` (ensemble thresholds and fusion, detector identity), `test_suggestion_store.py` (suggestion files with both channels in one file, run registry, clear keeps rejections and runs, pruning, concurrent writers), `test_autolabel_runner.py` (the batch loop of the GUI and the CLI: scopes, collections, per-image errors, cancel, trashed images, locked datasets skipped), `test_autolabel_cli.py` (the autolabel command: dry run, options, exit codes 1, 2 and 3) |
| Provenance | `test_provenance.py` (stamps), `test_marks_provenance.py` (marks, delete records, calibration candidates, corner files and solves) |
| Command-line tools | `test_cli_bootstrap.py` (the bootstrap every CLI shares: targets, log file, Ctrl+C, exit codes), `test_autolabel_cli.py` and `test_detect_chessboards_cli.py` (above), `test_docs_workspace_copy.py` (the documentation captures' workspace copy leaves out suggestions, run registries, locks and conflict copies) |
| Crash reporting and logging | `test_crash_reporter.py` (crash and report bundles, installed library versions and differences from the lock, dangling log link, previous session log in the report, one bundle per repeated failure, Ctrl+C is not a crash, crash dialog on the GUI thread for worker exceptions, unclean previous session detection, log-file sink), `test_help_menu.py` (**Report a problem…** entry in the Help menu), `test_log_utils.py` (timestamp format) |
| Layering | `test_layering.py` (no `frontend` or `PyQt6.QtWidgets` imports in `src/backend`) |
| Worker limits | `test_worker_limits.py` (`WorkerLimits.calculate`) |

## Known gaps (good next targets)

- The real detection models (`labels/detection/`) are faked in every test, so no test loads one.
- The image alignment functions of `stereo_alignment.py` (`align_*`) and the cache flush
  coordinator (`cache_flush_coordinator.py`) are only reached through the viewer tests and have no
  direct tests.

## Conventions

- Test real behavior, not a reimplementation of it. A test that simulates the
  logic it claims to check is worse than no test (it can pass while the code is broken).
- `@pytest.mark.skip` is for a real test that cannot run in some environment
  (missing or flaky dependency), not a placeholder for unwritten tests. Track
  those in `TODO.md` instead.
