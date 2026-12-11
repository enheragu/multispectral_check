# Chessboard Calibration Pipeline

This document covers the calibration pipeline in two parts. **Detection** finds the chessboard corners in each image. The **solve** then recovers the intrinsics of each camera and the extrinsic transform between the LWIR and visible cameras. The pipeline works with any chessboard pattern size and any image resolution. The last section describes our own setup and the failure modes seen on it.

---

## Detection Pipeline

Each image goes through the stages below in order, and detection stops at the first success. Detection from an image file (the path that the background detection tasks and `scripts/detect_chessboards_cli.py` use) first downscales the image so that its longest edge is at most `calibration_detection_max_edge` (1600 px, in `config.py`). Corners are stored as fractions of the image width and height, so they keep the same meaning at any scale.

```
1. findChessboardCornersSB on the image (base attempt)
   ↓ fails
2. Fast pre-check (two levels, on a 640 px copy with CLAHE)
   → both levels fail: skip stages 3 and 4, go to stage 5
   → at least one level passes: continue to stage 3
3. ROI-based SB
   → classic findChessboardCorners locates the board → crop → SB on the crop
     (CLAHE, stronger CLAHE, histogram equalization)
   ↓ fails
4. Enhancer pipeline (nine transforms in parallel, SB on each result)
   ↓ all fail
5. WithMeta fallback (interpolation allowed)
   → candidates: CLAHE | bilateral | bilateral + CLAHE on gray
   → refinement: if WithMeta finds the board, retry SB on a tight ROI to avoid interpolation
   ↓ fails
Return: not found
```

### Why this order

**SB (stage 1)** is the cheapest path and fails quickly on images with no pattern. It needs the full N×M grid to be detectable at once.

**Fast pre-check (stage 2)** keeps images with no board structure out of the more expensive stages. It runs two levels on a copy downscaled to a 640 px longest edge, with CLAHE applied:
- Level 1: `CALIB_CB_FAST_CHECK`, a quick gradient scan (~5 ms).
- Level 2: `CALIB_CB_ADAPTIVE_THRESH`, which is slower but catches low-contrast boards that `CALIB_CB_FAST_CHECK` misses.

When both levels fail, the image goes straight to WithMeta (stage 5). This way, boards too small or too tilted to be detected at 640 px still get a last attempt.

**ROI-based SB (stage 3)** handles a specific failure mode of SB on images with structured backgrounds, described in *Why findChessboardCornersSB Fails on Background-Heavy Images* below. The classic `findChessboardCorners` locates the board, and SB then runs on a crop around it with a margin of 1.5 squares (at least 15 px). It tries three versions of the crop: the CLAHE base, a stronger CLAHE, and histogram equalization. This stage runs before the enhancers for two reasons. A success skips the nine enhancer transforms, and a global enhancer can wash out a board that is faint only in its own region.

**Enhancer pipeline (stage 4)** applies nine transforms to the full image and runs SB on each result. Each one targets a different degradation, such as blur, low contrast, uneven lighting, overexposure, or sensor noise. The label of each transform appears in the debug log as `stage=enhancer:<label>`.
- CLAHE on the lightness channel (`clahe`).
- Normalization of each pixel by the local mean and standard deviation, so a dim board against a bright background keeps its contrast (`local_norm`).
- Division by a heavily blurred copy to remove slow lighting gradients, followed by CLAHE (`illum_flatten`).
- A gamma chosen per image so that the mean brightness maps to mid-gray (`adaptive_gamma`).
- Edge-preserving smoothing that reduces sensor noise (`bilateral`).
- Unsharp-mask sharpening for slightly blurred boards (`unsharp`).
- CLAHE on the brightness channel in HSV (`visible_boost`).
- Local (adaptive) thresholding into a black-and-white image (`adaptive_binary`).
- Inversion of the image (`invert`).

The transforms run in parallel, but their results are read in the order of the list: the first transform in the list that finds the board wins, whichever finishes first. This keeps the corners identical from run to run. Once a winner is known, the transforms still pending are cancelled.

A cancelled detection (a new dataset, the viewer closing) stops between stages, and between the enhancer results, instead of running the rest of the pipeline. Detection runs on the CPU only: OpenCV's OpenCL path is off for the whole app ([DESIGN_PHILOSOPHY §10](DESIGN_PHILOSOPHY.md#10-thread-safety--concurrency)), and the crops of stages 3 and 5 are copied to contiguous images before SB runs on them.

**WithMeta + ROI refinement (stage 5)** uses `findChessboardCornersSBWithMeta`, which can interpolate missing corners from a partly detected grid. It tries three candidate images: CLAHE, bilateral filtering, and bilateral filtering followed by CLAHE on the gray image. A result is accepted only if it passes the direct-corner ratio and the structural check (both described below). The pipeline then retries SB on a tight crop around the board (a margin of about one square, at least 15 px) with stronger contrast preprocessing. This refinement often turns an interpolated result into a fully direct one (see *Corner-Block Patterns*). If it fails, the interpolated result is kept.

---

## Corner-Block Patterns

For some board images, `findChessboardCornersSBWithMeta` detects the interior corners directly but interpolates the outermost row, the outermost column, or both. This document calls this a **corner-block pattern**.

Possible causes are:
- The outer frame of the board introduces a slight brightness gradient, which weakens the saddle-point response at the edge corners.
- On small or distant boards, the edge corners may not produce a strong enough local gradient.
- Perspective distortion can reduce the contrast unevenly.

### Structural check

Not all interpolated patterns are accepted. `_has_bad_interpolation_structure()` enforces these rules:
- At most **one** fully interpolated row and **one** fully interpolated column.
- Any such row or column must be on the **boundary** of the grid (first or last).
- A fully interpolated row or column inside the grid is rejected. It would bridge missing observations with no anchor on either side, so the grid model would not be reliable.

### Upgrading corner-block to fully-direct

After WithMeta locates the board (for example, with 36 direct and 13 interpolated corners), the pipeline crops a tight ROI around it and retries SB with stronger preprocessing. CLAHE with a higher clip limit on the crop often makes the edge corners detectable directly, and the result then has 100% direct corners.

---

## Direct-Corner Ratio Threshold

`findChessboardCornersSBWithMeta` returns a meta value for each corner. A corner counts as directly detected when its meta value is above `_META_DIRECT_THRESH` (0.5), and as interpolated otherwise. `_META_MIN_DIRECT_RATIO` sets the minimum fraction of directly detected corners for a WithMeta result to be accepted.

`_min_direct_corners()` rounds up with `math.ceil` on purpose. For example, with a ratio of 0.75 and 49 corners:
- `int(49 × 0.75) = 36` is wrong. The effective ratio drops to 0.735, which allows 13 interpolated corners.
- `ceil(49 × 0.75) = 37` is correct, with at most 12 interpolated corners.

The current value (0.73) allows a single corner block for our 7×7 pattern: one boundary row and one boundary column, 13 interpolated corners in all (`ceil(49 × 0.73) = 36` direct). Adjust it for a different pattern or use case. The structural check is an independent safety net.

---

## Why findChessboardCornersSB Fails on Background-Heavy Images

`findChessboardCornersSB` scans the *entire* image for saddle-like structures, builds a connectivity graph, and tries to fit an N×M regular grid to it. In images with structured backgrounds (glass facades, window grids, tiled floors), many false saddle points enter the graph. The algorithm can then fail to isolate the real board and returns False, even when the board is clearly visible.

The classic `findChessboardCorners` uses thresholding and contour detection. It is less sensitive to background structure, which makes it a good board locator in cluttered scenes.

---

## Detection Performance Notes

- **Parallel workers**: each image is detected in a dedicated thread pool (`ThreadPoolManager.calibration_pool`) with `max(2, min(8, cpu_count - 2))` threads. The enhancers of all images share a second pool of the same size. The environment variable `CALIBRATION_ENHANCEMENT_MAX_WORKERS` overrides the size of the enhancer pool only. Workspace operations use a separate pool.

The timings below are approximate and depend on the machine and the images.

- **No-board images**: the fast pre-check exits in ~0.3 s. WithMeta adds ~0.5–1.5 s for images where the pre-check fails.
- **Board images (easy)**: direct SB takes ~0.05 s.
- **Board images (hard)**: the full pipeline (ROI, enhancers, and WithMeta) takes up to ~2.5 s.
- **Effective scan time** depends on the worker count and the mix of images. As a rough guide, with six parallel workers and a mix of board and non-board images, expect ~3–5 minutes per 700-image dataset.

---

## OpenCV Versions

OpenCV 4.x returns chessboard corners as an (N, 1, 2) array, and OpenCV 5.x as an (N, 2) array. Every detection path reads them through one helper (`_corners_px`, which `_normalize_corners` also uses, in `backend/utils/calibration.py`), so the pipeline works with both. In tests on 4.13 and 5.1, both versions found the same boards, and the median per-corner difference between them was 0.004 px. `tests/test_calibration_synthetic.py` checks each detection path against a synthetic board.

The detection flags are always passed by keyword (`flags=...`). In `findChessboardCorners` and `findChessboardCornersSB`, the third positional argument is the output `corners` array, so flags passed there are silently ignored. Until this was fixed, the detector ran without the exhaustive search, the accuracy refinement, and the fast pre-check. A test checks that every call passes its flags by keyword.

The exhaustive search samples at random, so the same image could be found in one run and missed in the next, even with a single thread. The detector re-seeds OpenCV's random generator right before each `findChessboardCornersSB` call (`_SB_RNG_SEED` in `backend/utils/calibration.py`), which makes every detection reproducible for a given OpenCV version. On our calibration set, enabling the flags with the fixed seed found the same LWIR boards and three fewer visible ones, lowered the stereo error (0.74 px to 0.60 px), and made detection about 45% slower.

Each channel of a pair is detected independently. An exception in one channel is logged with its traceback and the OpenCV version, and the result of the other channel is kept. The failed channel is recorded as not evaluated (`None`) rather than as not found. A pair with no result in either channel is detected again the next time it is scheduled. A pair whose other channel has a result is detected again only by a forced re-detection, such as the **Re-detect already-marked images** option of the auto-search. The auto-search summary reports the number of images with detection errors.

The supported OpenCV range is in `requirements.txt`.

---

## Calibration Solve

Once corners are detected, calibration runs in two stages. The **intrinsic** stage solves each camera, and the **extrinsic** stage then recovers the rigid transform between the LWIR and visible cameras, using the intrinsics from the first stage. Both stages share an iterative outlier-rejection loop and an optional view cap before the solve.

### Object points in unit squares

Object points are laid out as a unit grid (`np.mgrid[0:cols, 0:rows]`), **not** scaled by the physical square size. The intrinsics (focal length, principal point, distortion) do not depend on this scale, so the solve is correct. As a result, the translation and the baseline in the extrinsic YAML are in chessboard squares. The physical scale is stored only as `square_size` in the intrinsic YAML: the side confirmed in the *Compute calibration matrices* popup, which is filled in with the square size that applies to the dataset (the one its intrinsic file already gives, else the workspace setting, else `chessboard_square_size_mm` in `config.py`); a value left as filled in is saved as it was written, unit included. The calibration report uses it to show the translation in metric units. Unit squares also keep any later board reconstruction consistent with the solver.

### Views a solve takes

One rule decides which views a solve takes, and the compute popup counts them with it. A view is taken when its image size is known, it has every corner of the pattern, and all its corners are finite numbers. The intrinsic solve of a channel takes the views of the most common image size of that channel (on a tie, the larger size); the stereo solve takes the pairs whose images have the size of each channel's intrinsics. The views left out are counted by reason in the log, in the popup, and in the status message at the end of the solve. A channel, or the stereo solve, with fewer than 3 views left is not solved, and its calibration stays as it was. A corner file with a point that is not a pair of finite numbers is ignored for that channel, with a warning that names it.

A solve never saves a camera matrix, distortion, rotation, translation, or error that is not finite, and a calibration file that holds one is broken (see [Lookup order](#lookup-order)). *View › Undistort images* applies a channel's calibration only to images of the size it was solved at.

### View cap and priority selection

The cost of `cv2.calibrateCamera` and `cv2.stereoCalibrate` is **superlinear** in the number of views or pairs, while the accuracy **saturates early**. The intrinsic RMS flattens around 30–50 views, and the six-degree-of-freedom stereo transform needs even fewer *good* pairs. On large datasets (hundreds of views), the full set costs a lot of time for no extra accuracy: an intrinsic solve on ~500 views can take ~1 hour.

At compute time, a dialog lets you cap the number of views (per channel) or pairs to keep, or tick **Use all**. The defaults are in `config.py` (`intrinsic_max_views_default`, `extrinsic_max_pairs_default`).

The cap is a pure function (`calibration/view_selection.py`) over lightweight records. It loads no images and uses only the corners already detected. Candidates are ranked by priority:

1. **Fully direct** corners come before interpolated ones. Interpolated views only fill the cap when there are not enough direct views. A stereo pair counts as direct only if *neither* channel was interpolated.
2. **Detected in both channels** gives a small bonus for intrinsic views, since a single-channel view is still valid there. It is always true for stereo pairs, so it has no effect on them.
3. **Coverage** comes from deterministic farthest-point sampling over a feature vector that needs no intrinsics. The features come from the board quad: the centroid (image position), the square root of the area (apparent size, a proxy for distance), and the length difference between opposite sides (foreshortening, a proxy for tilt). This spreads the kept views across image position, distance, and angle. For stereo pairs, the features come from the LWIR corners. The API also accepts a solvePnP pose per candidate (`ViewCandidate.pose`) for re-calibration with a prior camera matrix, but no caller sets it yet.
4. **Sharpness** is an optional tiebreak, **off by default**, and no caller enables it. Measuring it would require loading every image, which would cancel the speed-up.

Indicative `stereoCalibrate` scaling (single thread, `FIX_INTRINSIC`): 50 pairs ≈ 2 s, 100 ≈ 8 s, 200 ≈ 19 s, 400 ≈ 80 s, roughly quadratic. The rejection loop runs the solve several times, and the first round (on the full set) costs the most, so capping that round saves the most time.

### Intrinsic calibration

`cv2.calibrateCamera` runs once per channel (LWIR and visible), and the two channels solve **in parallel**. Each solve gives a camera matrix, distortion coefficients, and a reprojection error per view. The saved `reprojection_error` is the value that `calibrateCamera` returns for the final set of kept views.

### Extrinsic (stereo) calibration

`cv2.stereoCalibrate` runs with `CALIB_FIX_INTRINSIC`: the intrinsics of each channel stay fixed, and only the rigid rotation and translation between the two cameras are optimized. This is cheaper per pair than a full solve but still superlinear in the number of pairs. It needs pairs detected in **both** cameras, which are scarcer than single-channel detections.

The error of each pair is a cross-camera reprojection. solvePnP gives the board pose in each camera from that camera's detection and fixed intrinsics. The LWIR pose is mapped through (R, T) into the visible camera and projected there, and the visible pose is mapped into the LWIR camera in the same way. The error of the pair is the mean of the two RMS residuals, in pixels. It does not depend on depth or baseline. A pair whose board moved between the two captures cannot be explained by a single rigid transform, so it gets a large error.

The saved `reprojection_error` is the RMS of the per-pair errors of the kept pairs, the same values that the **Check calibration outliers** dialog shows. It is not the value that `stereoCalibrate` returns, which only goes to the log. `extrinsic_reject_ceiling_px` is compared with these same per-pair errors. The per-pair errors, together with the rotation and translation differences of each pair, are saved under `stereo` in `.calibration_errors_cached.yaml`.

### Outlier rejection (shared)

Both stages solve, compute the error of each view or pair, drop the outliers, and solve again. `*_reject_max_iters` counts solves, so there are at most `*_reject_max_iters - 1` rejection rounds. Each round of both stages is the same function (`reject_round` in `calibration/outlier_rejection.py`), with the settings of its stage:

1. **Ceiling first.** Errors above an absolute ceiling (`*_reject_ceiling_px`) are left out *before* the robust statistics are computed, so gross outliers do not inflate the median and MAD and loosen the band. If every error is above the ceiling, the statistics use all of them, and the threshold is still capped at the ceiling.
2. **Robust band.** A view or pair is kept when its error is at most `median + k · 1.4826 · MAD` (`*_reject_k_mad`), with the threshold clamped between a floor (`*_reject_floor_px`) and the ceiling.
3. **Stop** when a round would remove nothing, when removing would leave fewer than the minimum (`intrinsic_reject_min_views` / `extrinsic_reject_min_pairs`), or after the last allowed solve. In the last two cases, the views or pairs above the threshold of that round stay in the solution.

For intrinsics, the error of a kept view is its residual in the joint fit. A rejected view gets its error from solvePnP against the final intrinsics, so the **Check calibration outliers** dialog can show why it was dropped. For extrinsics, the error is the per-pair error described in the previous section.

The MAD test is *relative*, so the absolute ceiling is what drops clearly bad views or pairs when the whole distribution is poor, within the stop conditions above. The floor prevents over-pruning a good fit. All thresholds are in `config.py`.

For each channel, the **Check calibration outliers** dialog applies the same round to the saved errors of the images it lists: the calibration candidates and the images with an outlier flag. Its red cells are the errors above that round's threshold, and the overlays mark the errors above the same threshold.

**Unreliable results.** A solve can save a result that may be wrong, in two cases:

- It was solved with fewer views than `intrinsic_reject_min_views` (6), or fewer pairs than `extrinsic_reject_min_pairs` (10). Three are enough to solve, but the rejection never acts on so few, so a bad view or pair may remain.
- Too few views or pairs are under the ceiling. The stop conditions keep them all, and the final RMS error stays above the ceiling.

The solve still saves that result, since it may be better than none, but it marks it with `reliable: false` and the reason (`unreliable_reason`). The app then shows a warning, and the calibration report and the dataset statistics mark the result as unreliable in red. Adding or recapturing calibration images is the usual remedy. With our setup, the second case happened when a single short session with a moving board was calibrated on its own.

### Saving a solve

A solve computes everything it saves, the data of the calibration report included, before it writes anything, so cancelling it leaves the files as they were. An intrinsic solve rewrites only the channels it solved, in `calibration_intrinsic.yaml` and in `.calibration_errors_cached.yaml`, and keeps the other channel and the `stereo` section. A stereo solve rewrites `calibration_extrinsic.yaml` and the `stereo` section. The files of one solve are written together: when one cannot be written, those already written get their previous content back, and the message says that nothing was saved.

Only a saved solve changes anything else. The automatic outlier flags of the solved channels are replaced by the views that solve rejected, and, at a collection root, the calibration files of the collection's datasets are deleted so that they use the collection's calibration. A failed or cancelled solve keeps the earlier flags and files.

### Progress

Each rejection round reports its progress. A full line goes to the terminal (`[calib lwir] iter 3/5 · 268 views · RMS 0.341px`, `[stereo] …`) and a short label to the GUI progress bar. The intrinsic channels report separately, as they solve in parallel. In the `[stereo]` line, RMS is the value that `stereoCalibrate` returns, not the saved per-pair error.

---

## Calibration Source

Calibration is usually solved once for a whole collection, at its root, and its datasets use it. `calibration/calibration_resolver.py` is the only code that decides which calibration a dataset uses, and the only parser of the calibration files. The session (and with it the overlays, the undistorted and aligned views and the calibration report), the export, and `.stereo_alignment.yaml` all go through it, so they always agree.

### Lookup order

A dataset takes its calibration as a whole from **one** place, never mixed:

1. **Own**: `calibration_intrinsic.yaml` and `calibration_extrinsic.yaml` in the dataset folder.
2. **Collection**: the files of the nearest folder above the dataset that has any. Every folder above a dataset is a collection, so its datasets inherit what was solved at its root.
3. **Workspace default**: the default set with *Workspace › Default Calibration › Set from current dataset…*, stored in `.workspace_config.yaml` with paths relative to the workspace root.

The workspace root bounds the search: only folders strictly below it count, and calibration files at or above it are never used. A dataset in no known workspace (opened from the recent list, outside the open workspace and below no workspace settings file) has nothing to bound it, so every folder above it counts.

The first place with **any** calibration file is the source. Both files come from that place, and a missing one stays missing: a collection with an intrinsic file but no extrinsic gives its datasets no stereo calibration, even if the workspace default has one. A broken source is never replaced by the next one either. It is shown as broken, with its problem, in the status bar, the export dialog and the calibration report, until it is fixed. A source is broken when:

- a file cannot be read or parsed;
- the intrinsic file has no valid `channels` (each with a 3×3 `camera_matrix`, its `distortion` coefficients, and its `image_size` as `[width, height]`, all finite numbers), or gives `pattern_size` other than as `[columns, rows]` or `square_size` other than as `{value: <positive number>, unit: mm | cm | m}`;
- the extrinsic file has no 3×3 `rotation` or no 3-element `translation` of finite numbers;
- the workspace default points to missing files (for example, absolute paths written on another machine) or to files in two different folders, or the workspace settings file is malformed. The default must then be set again, or cleared, from the Workspace menu.

### Solving with an inherited calibration

Computing the intrinsic calibration of a dataset that inherits its calibration gives it its own intrinsic file; the dialog warns that it then has no stereo calibration until its extrinsic is computed too. Computing the extrinsic transform is refused while the intrinsics are inherited, since the dataset would end up with half its own calibration. The extrinsic solver records the intrinsic file it used, `intrinsic_ref: {file, solved_at, sha256}`. When the intrinsic file the dataset resolves to has another hash, the extrinsic is **stale** (`extrinsic_stale: true` in the calibration record below), and the calibration report says that the extrinsic must be computed again. It is unknown (`null`) without an extrinsic or an intrinsic, and for an extrinsic file written before `intrinsic_ref` existed.

Both solves also stamp their file with `provenance` (`{at, by, app_version, origin}`, origin `sweep:intrinsic` or `sweep:stereo`), and `updated_at`, the solve time read as `solved_at`, is a local time with its UTC offset.

### Where it shows

- **Status bar**: a dataset that does not use its own calibration shows where it comes from, such as "Calibration: inherited from BremenCalibration (collection)", in red with the problem when it cannot be used.
- **Calibration report**: for an inherited calibration, a header names the source and when its intrinsic and stereo parts were solved. The coverage and pose charts come from the chessboard images of the source dataset or collection, and the report never writes into another dataset. The report data is cached and computed again when the calibration files or the corner files change. A broken calibration shows the problem and how to fix it.
- **Reprojection errors**: the per-view and per-pair errors (read from `.calibration_errors_cached.yaml`, shown in the **Check calibration outliers** dialog) are shown only for a dataset's own calibration; an inherited calibration shows none, since it was solved on other images.
- **Export**: each dataset is exported with the calibration it resolves to. `.export_info.yaml` records it per dataset (`calibration`: source, source folder, and each file's name, solve time and SHA-256 hash) and keeps the content of every calibration applied once, in a `calibrations` map keyed by those hashes. Versions before 0.12.0 could combine a dataset's own intrinsics with the default extrinsic, and recorded only one snapshot.
- **`.stereo_alignment.yaml`** records the calibration it was computed with. At a collection root it is written only when every dataset below uses that same calibration; otherwise an existing one is deleted, so external tools never read a stale file.

### Calibration record

The outputs derived from a calibration say which one they applied with the same `calibration` block: `.export_info.yaml` once per exported dataset, and `.stereo_alignment.yaml` once.

```yaml
calibration:
  source: collection            # own | collection | workspace_default | none
  source_dataset: BremenCalibration   # folder of the files, relative to the workspace root
  intrinsic: {file: calibration_intrinsic.yaml, solved_at: '2026-06-30T11:02:41+02:00', sha256: 3f9a…}
  extrinsic: {file: calibration_extrinsic.yaml, solved_at: '2026-06-30T11:20:05+02:00', sha256: 81c0…}
  extrinsic_stale: false        # solved with other intrinsics (null: unknown)
  problem: null                 # why the calibration cannot be used, when it is broken
```

A missing file is `null`, and so is a solve time the file does not give. `.export_info.yaml` adds `calibration_not_applied` next to a dataset exported without its calibration, and keeps the content of each calibration once in its `calibrations` map, keyed by these hashes. Both files also record who wrote them, when, and with which app version (`generated`). Versions before 0.12.0 wrote `last_updated`, `last_updated_str`, `app_version`, and `generated_by` at the top of `.stereo_alignment.yaml` instead, and no calibration record.

### Imported calibration

*Calibration › Import calibration data* applies a calibration from one YAML file to the open dataset, for the session only: nothing is written. The file holds every channel's intrinsics under `channels`, as in `calibration_intrinsic.yaml`, and the stereo transform under `extrinsic`, as in `calibration_extrinsic.yaml`. An import replaces the whole calibration, so a file that lacks a channel or the extrinsic is refused, with a message that explains the format. While an imported calibration is applied, `.stereo_alignment.yaml` is neither written nor deleted.

---

## Corner Files and Calibration Candidates

The corner files (`calibration/<base>.yaml`, one per image) are the raw output of a detection, by the GUI or by `scripts/detect_chessboards_cli.py`. The calibration entries in `.image_labels.yaml` (candidate flag, per-channel results, outlier flags) are built on top of them, from the bottom up:

- **On open**, the corner files of the dataset, or of every dataset of a collection, are matched with the entries. A corner file of an image without an entry becomes an **automatic** candidate whose results say which channels have corners. An entry without results gets them from the file. An entry that already has results is never touched, so what a person or the GUI decided wins over the file. A corner file of an image that is no longer in the dataset creates nothing, and a corner file that cannot be read leaves the entry as it is.
- **Trash**: when a candidate's pair goes to the trash, its corners are kept with the archived entry in `.image_labels.yaml` and its corner file is deleted, also when the image was never displayed. **Restore** writes the corner file back and brings the entry back as it was (automatic or manual, outlier flags included).
- **Reset dataset** keeps the corner files, so the images with corners come back as automatic candidates with their detection results.
- **Outlier flags** belong to existing candidates: selecting outliers in the **Check calibration outliers** dialog never creates a candidate, and a rerun keeps the images excluded by hand.
- **Provenance**: each corner file records the detection that wrote it (`provenance`, origin `sweep:chessboard` from the GUI, `cli` from the command line), and each entry records how it became a candidate, its last detection, and each outlier flag (`provenance.candidate`, `provenance.detection`, `provenance.outlier.<channel>`). An outlier flag stamped `manual` was set by a person and survives every solve. Any other flag, or one without a stamp (written before provenance existed), is automatic: the solve offers its view again, and the flag is replaced by that solve's rejected views once its result is saved (see [Saving a solve](#saving-a-solve)).

### From the command line

`scripts/detect_chessboards_cli.py` runs the detection of the auto search over the datasets under the dataset, collection, or workspace folders it is given ([GUI_FUNCTIONALITIES.md](GUI_FUNCTIONALITIES.md#command-line-tools) lists its options and exit codes). It writes only the corner files; the images with corners become automatic candidates with their results the next time the dataset, or a collection that holds it, is opened in the viewer (the reconciliation on open, above). The workspace table refreshes after the run, but it counts those candidates only once the dataset has been opened.

The tool locks each dataset while it works on it. A dataset open in the viewer is skipped and reported, so there is no need to close it first; re-run with `--only <dataset>` once it is closed. Conversely, while the tool holds a dataset the viewer does not open it (or a collection that contains it) and offers to open it when it is free; workspace operations skip it. Its log goes to `logs/cli_detect_chessboards_cli_<time>.log`, and *Help › Report a problem…* and `scripts/make_report.sh` include the newest command-line log.

---

## Our Dataset Notes

*These notes describe the hardware and conditions of our LWIR and visible calibration setup. The algorithm is not limited to these parameters.*

- **Cameras**: LWIR at 640×480, visible at 1600×1200. Neither exceeds `calibration_detection_max_edge`, so detection runs at full resolution.
- **Pattern**: 7×7 inner corners (8×8 chessboard squares).
- **Common failure modes observed**:
  - Glass facades of buildings in the background: solved by the ROI-based SB stage.
  - Corner-block patterns (outermost row and column interpolated): usually upgraded to fully direct by the ROI refinement of WithMeta.
  - Very small or strongly tilted boards: these may only be detectable by WithMeta, and the pre-check may reject them at low resolution.
- **Motion blur (LWIR)**: the long exposure of the thermal sensor (~33 ms, compared with ~0.16 ms for visible) blurs the board when it moves. The detected LWIR corners then shift roughly uniformly relative to the visible ones. This has little effect on the intrinsic fit of each camera, but it inflates the **stereo** reprojection error, so the extrinsic outlier ceiling (`extrinsic_reject_ceiling_px`) is set to drop these blurred pairs.
