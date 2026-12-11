# Changelog

All notable changes to this project are documented in this file. The format follows the spirit of
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/): an `[Unreleased]` section plus
versioned, dated entries in reverse-chronological order (SemVer), with changes listed as
flat bullets prefixed by type (`Bugfix:`, `Feature:`, …) rather than grouped into
Added/Changed/Fixed sections.

Entries are compact and written for users: one bullet per topic, saying what changed and, briefly,
why. Small related fixes share one bullet as a comma-separated list. Changes that users do not
notice (refactors, renames, test suites) and implementation detail (file names, configuration
defaults, measurements) stay out; that detail belongs in `docs/`.

Note: Current runtime version is defined in [src/config.py](src/config.py).
Each release links to its git tag.

Versioning note: minor releases mark visible feature jumps; patch releases cover bugfixes and maintenance updates, including docs/help polish that does not change behavior.

## [Unreleased]
- Bugfix: the statistics panel could count a dataset's or a collection's tags and calibration images differently from the workspace table. Both now count them the same way, and the panel lists only the reasons present and each pattern by name.
- Bugfix: the red errors of the calibration outliers dialog and of the overlays, and the outliers log, each used their own threshold, none of them the one of the solve. All three now use the solve's threshold. A calibration solved with too few views or pairs to reject outliers is now flagged unreliable.
- Calibration: the *Auto-outliers* button is gone. To leave an image out of the calibration, uncheck it in the outliers dialog: it stays excluded in every later solve.
- Bugfix: a workspace folder that could not be read (a disk unplugged, for instance) closed the app; the workspace table now says so. After a refresh of the table, the save status in the status bar stopped following the open dataset.
- Bugfix: *Clear empty dataset folders* kept a folder that held only the app's files and the hidden files that macOS Finder or Windows Explorer leave in a folder. It now offers it and deletes those files with it.
- Bugfix: the duplicate sweep tagged both copies of a repeated image, so *Delete marked* removed every copy. It now tags only the repeat, and a sweep through every image removes the tags that older versions left on first copies: run it again before *Delete marked* in datasets swept with an older version. Run again from the Dataset menu, it also compared images with how their neighbours looked at the previous run.
- Bugfix: missing-pair tags could send good pairs to the trash: a channel folder that could not be read, or a whole channel not copied yet, tagged every pair, and a pair completed later kept its tag. Such a dataset now gets no tag and a warning, and the tag goes once the pair is complete (a tag set by hand stays). Opening a collection now tags its incomplete pairs, as opening a dataset does.
- Bugfix: the sweep ✓ differed between the workspace table, the open collection and the two menus. A collection row showed ✓ with one dataset swept; a sweep on an open collection gave no ✓ to any dataset when one image failed; and the pattern sweep recorded itself with no template, with an image it could not read, or after pairs came back from the trash. ✓ now means that the sweep went through every image the dataset had then; a dataset without pairs stays –, and a collection shows ✓ once every dataset with pairs has it.
- Bugfix: the blur/motion sweep of an open collection judged images against the whole collection instead of their own dataset, a pattern sweep that ended after *Delete marked* tagged pairs already in the trash, and opening another dataset did not stop the pattern sweep.
- Bugfix: sweep reports and side effects: running a blur or pattern sweep again counted 0, as tagged images were left out; the workspace summary counted skipped datasets as processed, left out a dataset it could not open or save, did not say that the pattern sweep had no template, and named datasets by folder only; a blur sweep stopped by a delete or restore said nothing; a folder that could not be entered stopped the whole workspace sweep; opening a dataset whose status file could not be read wrote a new copy of it every time; and some status messages were in Spanish.
- Bugfix: Esc did not cancel the box being drawn, a collection showed the missing-pairs sweep as not done, the label count could stay outdated when labels were saved while it was being counted, *Reset* removed the dataset from the recent list, *Undistort images* drew the images twice, and the outliers and sweep tables were saved inside the source code instead of next to the session log.

## [0.12.3](https://github.com/enheragu/multispectral_check/releases/tag/v0.12.3) - 2026-12-11
- Bugfix: labels projected to the other channel (the [P] boxes and the exported labels) landed off their objects, worst from visible to LWIR, and ignored lens distortion and the export's undistortion and crop; a box edited in the *Max Overlap* view was saved off its place. The viewer and the export now share one exact projection. Parallax fine-tuning saved by older versions starts again from zero.
- Bugfix: deleting, restoring and resetting could lose files, tags or corners. *Reset* dropped incomplete pairs, the corners of trashed calibration candidates and the dataset note; deleting an image also trashed the companion files (LiDAR, odometry) of another image whose name starts the same way; deleting in a collection could do nothing or move other pairs than the ones confirmed; and a write error half-way lost corners. Every file and record is now kept, and every reset says how many pairs stay in the trash.
- Bugfix: two data operations (delete, restore, untag, reset, sweeps) could run at once and lose files. Only one runs at a time now, and opening another dataset during *Delete by reason* waits for it to end.
- Bugfix: *Clear empty dataset folders* could delete a folder holding child datasets with images. It now lists what it will delete and deletes only folders with nothing but the app's own files.
- Bugfix: an unreadable dataset status file was taken as empty and overwritten, which lost its tags, trash records and note. The dataset now opens without saving, with a warning, and workspace operations and the chessboard command skip it.
- Bugfix: failed saves were never retried and could be reported as saved, and a note, an unmarked calibration candidate or its corners could be lost or come back when they changed during another save or a detection. Saves are now retried; one that fails twice asks whether to retry, save a copy in another folder, discard or cancel, and deleting, restoring, untagging and resetting are refused until the dataset can be saved.
- Bugfix: a calibration solve could erase the other channel, save half a result, or save as reliable a result from too few, corrupt or differently sized views. A solve now saves everything or nothing, keeps what it does not solve, uses the views of the most common image size and says which it leaves out. A failed solve keeps the automatic outliers, the report follows changes to the corners, and *Undistort images* is not applied to images of another size.
- Bugfix: the chessboard square size of the workspace was ignored. *Compute calibration matrices* now asks for it, filled in with the size in use and where it comes from; a calibration saved by an older version may give the app default instead, so check it there.
- Bugfix: exporting again into the same folder left files of the earlier export, and images or labels that could not be read, written or projected were left out silently. The export now replaces only an earlier export of the app, after asking, refuses a folder holding other files, and counts and shows every image or label it could not export.
- Bugfix: Del on an image with another tag removed the tag instead of replacing it, an automatic tag removed by hand could come back, the filter was not updated after *Delete by reason*, a sweep started while another was finishing could not be cancelled, the viewer left the current image after deleting or restoring, the notes table and *Reset selected* could act on another dataset in a workspace with collections, the view placeholders were never shown, and a failed copy of the workspace label schema raised an error.

## [0.12.2](https://github.com/enheragu/multispectral_check/releases/tag/v0.12.2) - 2026-12-10
- Feature: attribute suggestions with SigLIP 2, together with the detector (recommended, on by default in *Configure model…* and the CLI) or for the labels already there (*Labelling › Suggest attributes for labels…*, `--attributes-only`). Only empty attributes that the labels YAML marks with `suggest` are filled, when the model is sure, and they stay unconfirmed until someone reviews them; runs and labels record the model and its probabilities, which older versions drop when they save.
- Feature: a class's `min_confidence` can differ per channel, so it can be stricter in LWIR than in visible.
- Feature: without a usable GPU, the app says why (no NVIDIA GPU, or one CUDA cannot use) and asks before running the labelling models on the CPU; the CLI stops unless `--allow-cpu`, and problem reports include the GPU check.
- Feature: labels YAML 2.1.0, with stricter per-channel thresholds and attribute rules for persons, tuned on our dataset. Versions before 0.12.2 refuse it (and any labels YAML with per-channel thresholds), so update every machine that opens a dataset using it.

## [0.12.1](https://github.com/enheragu/multispectral_check/releases/tag/v0.12.1) - 2026-12-03
- Bugfix: with an older label schema, boxes drawn or edited by hand were saved with a confidence of 0 and shown as detector output.

## [0.12.0](https://github.com/enheragu/multispectral_check/releases/tag/v0.12.0) - 2026-12-03
- Feature: detector boxes are kept as suggestions to accept, edit or reject; what a person rejected or saved with another class is not proposed again. *Run labelling on dataset…* runs in the background, `scripts/autolabel_cli.py` labels datasets, collections or a workspace from the terminal (e.g. overnight), and the label report shows the acceptance rate per class.
- Feature: provenance on labels, tags, calibration and exports (when, who, app version, and the model and run of an accepted suggestion); *Labelling › Labeller name…* sets the author. Versions before 0.12.0 remove these fields when they save, so update every machine first.
- Feature: one program at a time per dataset (*Dataset in use* dialog; the command-line tools skip datasets in use), and changes made on disk by another program are never overwritten.
- Calibration: a dataset uses its own calibration, else its collection's, else the workspace default, always whole from one place; the viewer, report and export show which, and an imported calibration must be complete.
- Labelling: default schema 2.0.1 tuned on real data (fewer, reliable classes; street lamps by hand only), per-class detector phrases and thresholds in the labels YAML, and attribute propagation that never overrides a person.
- Breaking: `detect_chessboards_cli.py` takes dataset, collection or workspace folders as arguments (no `--dataset` or `--overwrite`), and `.stereo_alignment.yaml` and the cache files changed their date fields (see docs/).
- Bugfix (critical): the duplicate sweep did nothing on collections while recording it as done, and could miss duplicates. Run it again on the datasets that matter.
- Bugfix: sweeps report honestly (cancelled or incomplete ones are not recorded as done), the blur/motion and pattern sweeps behave the same in the Dataset and Workspace menus, and "Untag all" and untag by reason now reset the tags.
- Bugfix: opening a dataset no longer rewrites its files, nested datasets are found everywhere, EXIF-rotated images are read as stored, and label edits, Grounding DINO classes, the outliers dialog and corner files work as expected.
- Bugfix: a rare crash during the chessboard search; chessboard detection no longer uses the GPU.

## [0.11.2](https://github.com/enheragu/multispectral_check/releases/tag/v0.11.2) - 2026-11-30
- Bugfix: an error in a background task crashed the app while showing the "Unexpected error" message, and reports made after a restart left out the log of the session that failed.
- UI: after a sudden close (crash, freeze, or out of memory) the next start offers a problem report, and reports include the display session, memory, and the libraries that differ from the tested versions. A repeated error creates a single report, and Ctrl+C no longer counts as a crash.

## [0.11.1](https://github.com/enheragu/multispectral_check/releases/tag/v0.11.1) - 2026-11-28
- Bugfix (critical): chessboard detection works with OpenCV 5 (every board was discarded), and an error in one camera no longer discards the other's result.
- Bugfix (critical): workspace sweeps skipped every dataset, and the Dataset menu pattern sweep always failed.
- Bugfix: workspace operations and the open dataset no longer overwrite each other's changes.
- Bugfix: a dataset with labels in both channels could be taken for a collection and open empty from the recent list or at startup.
- Calibration: detection applies the exhaustive and accuracy options that were being ignored, and is deterministic (but slower).
- Calibration: solves above the error ceiling are marked unreliable, and the parallax is recomputed when the calibration changes.
- Bugfix: restore from trash by reason, with a collection open, and for images in subfolders; Clear empty dataset folders no longer deletes fully trashed datasets.
- Bugfix: Pattern match in the reason menus and filters, Ctrl+Shift+R, collection labelling, the current reason in the right-click menu, pair counts of unopened datasets, the default label schema at startup, the export provenance parallax, zero-padded metadata values shown as octal numbers (000730 as 472), the Stereo max stat labelled as squares instead of px, and an interpolation crash.
- UI: start screen with a link to the getting started guide, and Help > Report a problem… bundles the logs and library versions into a zip.
- Build: pinned dependency versions with an exact lock for the installer, and logging of previously silent failures.
- Docs: getting started guide with scripted screenshots, docs reviewed against the code, MIT license, and citation metadata.

## [0.11.0](https://github.com/enheragu/multispectral_check/releases/tag/v0.11.0) - 2026-06-30
- Calibration: the intrinsic and stereo solves show live progress (round and RMS), can cap how many views/pairs they use (keeping the best by priority) so large sets calibrate in minutes instead of about an hour, and always drop absurd views/pairs via an absolute reprojection-error ceiling on top of the robust median/MAD rejection.
- Calibration: detection now uses adaptive per-image contrast enhancers instead of global equalization, so faint boards against high-contrast backgrounds are no longer washed out (about 11% faster, no detection regressions).
- Calibration: data is safer to relocate. Solving a collection clears stale per-child calibration files, and the workspace default calibration is stored relative to the workspace root so it survives a move or remount (missing files warn instead of silently falling back).
- Blur/motion sweep: less noisy auto-marking (motion also requires at-or-below-median sharpness, blur needs a clearer relative drop, marking is skipped below a minimum sample count, all config-tunable). It suggests review candidates, not a ground-truth blur gate.
- Bugfix (critical): the blur/motion sweep crashed the app on the first image and then stalled after the first batch; both fixed.
- Bugfix: state and persistence, so datasets stay consistent. Loading a dataset or switching workspace fully unloads the previous one (no foreign marks), sweep flags and pending flushes are no longer lost on close, and workspace "Delete by reason" / trash-restore now honor the unified `{reason, auto}` mark format.
- Bugfix: rendering and UI. Fixed alignment fallbacks (null pixmap, stale cached transform), "Label dataset" crashing, editing a workspace note dropping the label count, collection mark routing on nested layouts, editing the wrong annotation box, and the calibration report listing every rejected view instead of a count.
- Theme: force a light palette at startup so inputs no longer render black-on-black under a dark OS theme.
- Cleanup: removed dead modules and orphaned helpers with no consumers.

## [0.10.4](https://github.com/enheragu/multispectral_check/releases/tag/v0.10.4) - 2026-06-10
- Calibration detection: ROI-based SB fallback rescues boards with complex backgrounds (glass facades, tiled surfaces); classic algo locates board, SB runs on tight crop.
- Calibration detection: WithMeta ROI refinement upgrades interpolated edge-corner results to fully-direct by retrying SB on a tight crop with stronger contrast.
- Calibration detection: fast pre-check upgraded to two levels (FAST_CHECK + ADAPTIVE_THRESH on CLAHE downscale); boards too small for pre-check still reach WithMeta fallback.
- Auto-search dialog: checkbox "Re-detect already-marked images" (checked by default) re-runs detection on the full set; clears stale outlier flags so calibration re-evaluates from scratch.
- Calibration solve: intrinsic and extrinsic outlier flags reset automatically at the start of each solve so stale flags from previous runs no longer pre-exclude pairs.
- Calibration outlier policy: tightened rejection threshold from k=3.5 to k=2.5 (MAD-based) for both intrinsic and extrinsic to better exclude noisy borderline views.
- Calibration report: summary now shows "X used, Y rejected" instead of just sample count; outlier panel shows count of views above threshold.
- Bugfix: interpolated corner count missing from stats/workspace after restart (`has_interp` not propagated on lazy corner load).
- Bugfix: forced re-detection of already-marked images did not overwrite corner YAML; stale YAML now deleted if re-detection fails.
- Bugfix: overlay crash when drawing interpolated corners.
- UI: consistent `QCheckBox` style with tick mark across all dialogs.
- Add `docs/CALIBRATION.md` documenting the chessboard detection pipeline and calibration process.

## [0.10.3](https://github.com/enheragu/multispectral_check/releases/tag/v0.10.3) - 2026-06-10
- Calibration corner detection: `findChessboardCornersSBWithMeta` added as last-resort fallback; patterns with ≥75 % directly detected corners are accepted, the rest flagged as interpolated. Partial detection count shown in stats/overlay and persisted in YAML as `*_meta` lists.
- Calibration thread pool: increased worker count for faster parallel detection.
- Bugfix: workspace panel image count used intersection (complete pairs only), while title bar and carousel used union (all navigable images); both now use union so single-channel images are counted and missing-pair detection remains meaningful.
- Bugfix: autosearch progress bar lingered indefinitely after completion when any detection failed (e.g. images missing LWIR); failed detections now advance the progress counter and the bar force-closes when the detection queue goes idle.

## [0.10.2](https://github.com/enheragu/multispectral_check/releases/tag/v0.10.2) - 2026-06-09
- Bugfix: workspace scan silently skipped collections whose folder name matched a reserved word (e.g. `Calibration`); now emits a warning and shows a dismissible banner in the workspace panel listing the affected folder names.
- Bugfix: taskbar icon missing on GNOME/Wayland; added `setDesktopFileName` call and `scripts/install.sh` to register the `.desktop` entry.
- Feature: companion directories (`lidar_*`, `odom`, `dht22`, `gnss`, …) are auto-discovered at load time and moved/restored together with `lwir`/`visible` on delete and restore operations. Datasets without extra directories are unaffected.
- Bugfix: two overlapping tqdm bars appeared in terminal during calibration auto-search; the redundant queue-level bar is now suppressed while auto-search is active.
- Scripts: `coverage/` subfolder groups the coverage helpers; one-shot migration and utility scripts moved to `deprecated/`.
- Cleanup: removed the subpixel-refinement feature end to end (refiner, menu entries, `*_subpixel` data); `findChessboardCornersSB` already returns subpixel-accurate corners and the extra pass only degraded low-contrast LWIR.
- Bugfix: extrinsic outlier filtering used a depth-noisy PnP metric that missed bad pairs; replaced by a per-pair stereo reprojection error. Both intrinsic and extrinsic calibration now auto-reject outliers iteratively (robust median+MAD) by default, with the excluded views/pairs reviewable/re-includable in the outlier panel.
- Reprojection error now has a single source (the per-view/per-pair residuals cache): the extrinsic value is the RMS of kept per-pair errors, so outlier panel, stats panel and report agree. Removed its duplicate persistence in the summary cache and per-image archive.
- Bugfix: outlier dialog kept stale checkbox state on refresh, so auto-excluded pairs looked included (and could be re-included on close).

## [0.10.1](https://github.com/enheragu/multispectral_check/releases/tag/v0.10.1) - 2026-05-21
- Export PDF in calibration report and label report (vectorized text via QTextDocument; charts embedded as PNG).
- Calibration report: pre-compute and cache plot data (chessboard quads, pose diversity) to `.calibration_report_cache.yaml` on solve; dialog loads from cache instead of reloading all corner files on each open. Cache is invalidated when calibration timestamp or GUI version changes.

## [0.10.0](https://github.com/enheragu/multispectral_check/releases/tag/v0.10.0) - 2026-05-20
- Inter-frame attribute propagation: new toggle in the Labelling menu (on by default). After any annotation action the system matches annotations in adjacent frames by class and spatial overlap (IoU + Lucas-Kanade optical flow) and copies missing attributes without overwriting existing values. Propagated fields are highlighted in the annotation editor so the user can review and correct them.
- Calibration report, pattern pose diversity: three charts showing tilt scatter, distance histogram, and tilt-vs-distance scatter, derived from the stored corner detections via `cv2.solvePnP`. Distances shown in metres when the chessboard square size is known.
- Calibration report, extrinsic section: translation in metres (falls back to pattern squares when square size is unknown); rotation supplemented by roll/pitch/yaw in degrees (ZYX Euler).
- Auto-detection labels: confidence percentage shown on the bbox overlay (e.g. `person 85% ⟳`); label text clamped to stay within image bounds.
- UI style overhaul: unified 3-tier color hierarchy (window → content area → panels), consistent table/tree headers and hover states, native checkbox/radiobutton rendering, progress bar sizing, rounded tab styling, clickable logo (opens About), fixed image view panel backgrounds.
- Reuse default GUI style for Calibration Report and Label Report view. Better generalization of Widget and Group instantiation.

## [0.9.2](https://github.com/enheragu/multispectral_check/releases/tag/v0.9.2) - 2026-05-19
- Bugfix: prev and next boton in viewer were not working.
- Store GUI version in generated files for an easier tracking of issues.
- Bugfix: per-class `min_confidence` thresholds defined in the label YAML were never applied: `Annotation.confidence` was left at its default (1.0) because `detection.confidence` was stored only in `attributes` dict, not in the dataclass field read by the filter.

## [0.9.1](https://github.com/enheragu/multispectral_check/releases/tag/v0.9.1) - 2026-05-13

- View › Labels display submenu: new toggle to show/hide projected (cross-channel) labels independently of the base labels toggle; preference persists across sessions.
- Calibration report updates: distortion map charts (barrel/pincushion per channel), FOV and focal length per channel, chessboard coverage visible when using workspace default calibration.
- Bugfix: stereo alignment FOV projection (all three modes) was feeding undistorted LWIR crop bounds to the homography instead of raw calibration corners, causing the FOV Focus box to appear ~4% too small per side; corrected draw order so the FOV Focus rectangle is always visible.
- Bugfix: autosave triggered correctly when accepting a label from the automated labelling toolchain.

## [0.9.0](https://github.com/enheragu/multispectral_check/releases/tag/v0.9.0) - 2026-05-06

- Dataset export system: new backend pipeline (`src/backend/services/export/`) with image processing (undistort, parallax correction, optional downscaling) and label export (COCO/YOLO converters).
- Export dialog (`src/frontend/widgets/export_dialog.py`): workspace tree selector, per-dataset toggles, progress bar, and background worker thread so the UI stays responsive during long exports.
- Stereo alignment snapshot (`src/backend/services/stereo_alignment_export.py`): writes `.stereo_alignment.yaml` at dataset level whenever calibration or parallax changes, so external tools can replay the same alignment without the GUI.
- About dialog (`AboutDialog`): dedicated popup showing app name, version, description, repository, and issue tracker links; reads all metadata from `config.py`. Banner image added to the help dialog header.
- Changed default auto-parallax reference depth from 30 m to 10 m.
- Minor fixes in Grounding DINO detector and stereo alignment utility.

## [0.8.2](https://github.com/enheragu/multispectral_check/releases/tag/v0.8.2) - 2026-04-24

- Centralized app metadata in [src/config.py](src/config.py): `APP_NAME`, `APP_VERSION`, `SUPPORT_EMAIL`, `REPO_URL`, `ISSUES_URL`, `APP_DESCRIPTION`.
- Help and About dialogs now read version and contact data from `config.py` instead of hardcoded strings.
- Added application logo and banner assets under `src/frontend/resources/media/` (multiple sizes + `.ico`).
- Updated README with logo, banner, and a link to this changelog.

## [0.8.1](https://github.com/enheragu/multispectral_check/releases/tag/v0.8.1) - 2026-04-23

- Fixed filename-extension casing in the image loader: images are resolved by stem so upper/lower-case variants (`.jpg`/`.JPG`) are treated consistently.
- Added `apply_parallax_correction` toggle and `effective_parallax` logic: correction can be disabled at runtime without removing calibration reprojection; the viewer persists the preference and reloads on change.
- Session robustness: decode-check and warning when image decoding fails to avoid silent errors during dataset processing.
- Extended help text and added a menu action to clarify the distinction between calibration reprojection and additive parallax correction.

## [0.8.0](https://github.com/enheragu/multispectral_check/releases/tag/v0.8.0) - 2026-04-23

- New stereo-alignment utility (`src/backend/utils/stereo_alignment.py`): computes fixed-distance parallax correction and exposes transform helpers consumed by viewer and export flows.
- Viewer controls for parallax: amount sliders, enable/disable toggle, and auto-parallax estimation; all settings persist in the workspace config.
- Export pipeline updated to apply parallax and undistort corrections so exported datasets reflect the active alignment.
- Updated UI, help text, and docs/screenshots to document the new alignment controls.
- Bugfix: image loader normalizes filename extensions (upper/lowercase); casing handling continued and finalized in 0.8.1.

## [0.7.1](https://github.com/enheragu/multispectral_check/releases/tag/v0.7.1) - 2026-03-10

- Updated README and the label configuration schema (`config/labels_multiespectral_dataset.yaml`) after dataset-driven validation.
- Minor docs and configuration polish; no behaviour-changing code beyond configuration adjustments.

## [0.7.0](https://github.com/enheragu/multispectral_check/releases/tag/v0.7.0) - 2026-03-10

- Label report dialog and backend `label_summary_derivation` pipeline: aggregates label counts, per-class stats, and export-ready summaries across the workspace.
- Per-class minimum confidence thresholds in the autolabelling pipeline; default thresholds tightened to reduce false positives during batch inference.
- Calibration reporting: chessboard visualization and reprojection-error plots added to help QA calibration quality.
- UI/Docs: labelling-focused screenshots and entries added to `docs/GUI_FUNCTIONALITIES.md`; help text updated.
- Stability: small fixes to workspace inspector and label storage for robustness on larger datasets.

## [0.6.1](https://github.com/enheragu/multispectral_check/releases/tag/v0.6.1) - 2026-03-09

- Added x5 fast-forward and fast-reverse navigation buttons to the image viewer (jump 5 images at a time).
- Added a "Go to index" action so users can jump directly to a specific image pair by number.

## [0.6.0](https://github.com/enheragu/multispectral_check/releases/tag/v0.6.0) - 2026-03-05

- Grounding DINO detector backend (`src/backend/services/labels/detection/grounding_dino.py`) for zero-shot large-model detections.
- Detector factory (`detector_factory.py`) and ensemble detector (`ensemble_detector.py`) to select and combine multiple detection backends at runtime.
- Label service updated to consume detection outputs: normalizes bounding boxes and inserts batch results into label storage for review.
- Batch inference path: run detection over a full workspace in batches with progress reporting via the UI progress queue.
- Small UX fixes in the label editor and marking controller to accommodate detection-assisted labelling flows; fixed early issues reported during external testing.

## [0.5.1](https://github.com/enheragu/multispectral_check/releases/tag/v0.5.1) - 2026-03-04

- Dataset session: normalized loaded override types to avoid edge cases on workspace files written by older versions.
- Configuration: `default_dataset_dir` now defaults to an empty path to avoid embedding developer-specific paths in new installs.
- Label editing: class-selection validation in the label edit dialog; OK is enabled only when a valid class is selected.
- Viewer: removed fragile sweep-flag sync paths and improved missing-pair handling; runtime validation ensures users must pick a valid class when adding labels.
- Workspace selection: detect when the chosen root is actually a dataset directory (`lwir/` + `visible/`) and prompt the user to select the correct parent folder.
- Collected early bugfixes reported by external testers; tightened dialogs for more predictable behavior on varied datasets.

## [0.5.0](https://github.com/enheragu/multispectral_check/releases/tag/v0.5.0) - 2026-02-13

Released with updated documentation and in-app help for external users:
- Expanded the help dialogs and user-facing messages in the app to match the new docs.
- Added the main project documentation set, including design philosophy and GUI functionality docs.
- Updated the README with installation and environment guidance.
- Unified the language across documentation.

## [0.4.0](https://github.com/enheragu/multispectral_check/releases/tag/v0.4.0) - 2026-02-06

- Major refactor of label subsystem: centralized label types, storage, and service logic.
- New label service architecture: `label_service.py` (unified labelling API), `label_storage.py` (persistence), `label_types.py` (shared data structures).
- Bounding-box transform utilities: `bbox_transform.py` for format conversions and geometric operations.
- Format converters: added COCO and YOLO converters to support dataset export and import pipelines.
- Detection backends: added YOLOv8 detection integration (`src/backend/services/labels/detection/yolov8.py`) and detection factory infrastructure for extensibility.
- Label editing UI: new `label_edit_dialog.py` with rich attribute editing (class, occlusion, truncation, bbox, class-specific fields) and validation against label config.
- Image viewer integration: expanded viewer with labelling workflow support, annotation canvas, and label-list synchronization.
- Statistics and workspace improvements: refined stats panel and workspace inspector to correctly track and display label counts and validation state.
- Configuration: added `config/labels_multiespectral_dataset.yaml` defining label classes, attributes, and defaults for projects.

## [0.3.1](https://github.com/enheragu/multispectral_check/releases/tag/v0.3.1) - 2026-01-20

- Consolidated YAML I/O utilities into `src/common/yaml_utils.py` to reduce boilerplate across the codebase.
- Refactored marks data format in cache service: unified manual and auto-marks into a single format to simplify storage and reduce redundancy.
- Cache consistency: simplified outlier/augmentation tracking and fixed edge cases in mark normalization and override conversion.
- Calibration workflow: improved intrinsic/extrinsic solver robustness and added logging for convergence and failure cases.
- Statistics and summary derivation: optimized stats computation and fixed display issues; improved robustness for edge-case datasets.
- View state controller: introduced new controller to centralize viewer state and cache-preference handling.
- Image viewer: stabilized annotation workflows and viewer/overlay synchronization; removed debug-specific plumbing.
- GUI polish: minor layout fixes, improved help text consistency, and cleaned up debug scripts.

## [0.3.0](https://github.com/enheragu/multispectral_check/releases/tag/v0.3.0) - 2026-01-14

- Consolidated the separate tool areas into a single, integrated review surface (viewer + tool panels), simplifying navigation and session flow.
- Moved and reorganized core services into a `backend` package: dataset loading, session handling, workspace scanning, and workspace inspector.
- Added and refactored calibration subsystems (`calibration_controller`, `calibration_workflow`, `calibration_mixin`) to centralize intrinsic/extrinsic tooling and reporting.
- Introduced overlay orchestration and matching-FOV plumbing to support alignment previews and overlay workflows used by review and export.
- Integrated detection and filtering hooks into the GUI: `filter_controller`, `filter_workflow_mixin` and pattern-sweep support for batch operations.
- Improved workspace/dataset management with `dataset_handler`, `workspace_manager` and stabilized session/state handling used by the viewer.

## [0.2.0](https://github.com/enheragu/multispectral_check/releases/tag/v0.2.0) - 2025-12-15

- Introduced the labelling toolchain: `label_workflow.py` and `labeling_controller.py` for annotation workflows, plus `config/labels_coco.yaml` schema for label configuration.
- Refactored code into a `services/` package structure: moved calibration, overlays, and signatures into separate modules for better maintainability.
- Added marking and progress management: `marking_controller.py` for mark operations and `ui/progress_queue.py` for async task progress reporting.
- Overlay improvements: new overlay prefetcher and workflow modules for efficient overlay caching and rendering.
- Signature scanning: added `signature_scan_manager.py` to support signature-based dataset scanning and organization.
- Image viewer refactor: streamlined viewer logic by extracting workflows into dedicated services; improved separation of concerns.
- Documentation: added `TESTS.md` with testing procedures and updated README with setup/usage guidance.

## [0.1.1](https://github.com/enheragu/multispectral_check/releases/tag/v0.1.1) - 2025-12-15

- Visual polish: enhanced `src/widgets/style.py` with improved colors, spacing, and theming for a more cohesive look.
- Progress panel: refined progress panel rendering and status display for better clarity during long operations.
- Calibration dialogs: minor improvements to calibration check and outliers dialogs for better UX.
- Documentation: cleaned up and trimmed README for clarity.

## [0.1.0](https://github.com/enheragu/multispectral_check/releases/tag/v0.1.0) - 2025-12-15

- Core image viewer with multispectral image display, navigation, and overlay support.
- Dataset loading and management: `dataset_loader.py` for discovering and loading multispectral dataset structures; `dataset_session.py` for session state.
- Calibration toolchain: integrated calibration controller, solvers (intrinsic/extrinsic), and refinement tools; chessboard detection and reprojection.
- Cache system: workspace and session caching with persistent writers.
- Overlay system: overlay orchestration, prefetching, and workflow support for alignment visualization.
- Utility modules: calibration helpers, duplicate detection, overlay math, filter modes, and progress tracking.
- UI framework: `ui_mainwindow.py` with menu/toolbar; dialog infrastructure (calibration check, outliers, help); panels for stats and progress.
- Styling and widgets: unified theming, zoom/pan controls, and responsive layout framework.
- Documentation: README with project overview and requirements tracking.


# Useful notes :)

> To commit a new release: update version in `config.py` and add the new section in the changelog with the tag URL (tag name is known in advance with the name). Commit, tag, push.
> ```sh
> git add <files>
> git commit -m "Release vN.M.P"
> git tag -a vN.M.P -m "vN.M.P"
> git push origin main
> git push --tags
> ```