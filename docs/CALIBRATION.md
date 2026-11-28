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

Object points are laid out as a unit grid (`np.mgrid[0:cols, 0:rows]`), **not** scaled by the physical square size. The intrinsics (focal length, principal point, distortion) do not depend on this scale, so the solve is correct. As a result, the translation and the baseline in the extrinsic YAML are in chessboard squares. The physical scale is stored only as `square_size` in the intrinsic YAML (from `chessboard_square_size_mm` in `config.py`), and the calibration report uses it to show the translation in metric units. Unit squares also keep any later board reconstruction consistent with the solver.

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

Both stages solve, compute the error of each view or pair, drop the outliers, and solve again. `*_reject_max_iters` counts solves, so there are at most `*_reject_max_iters - 1` rejection rounds. Both stages take the threshold of each round from the same helper (`compute_reject_threshold` in `calibration/outlier_rejection.py`):

1. **Ceiling first.** Errors above an absolute ceiling (`*_reject_ceiling_px`) are left out *before* the robust statistics are computed, so gross outliers do not inflate the median and MAD and loosen the band. If every error is above the ceiling, the statistics use all of them, and the threshold is still capped at the ceiling.
2. **Robust band.** A view or pair is kept when its error is at most `median + k · 1.4826 · MAD` (`*_reject_k_mad`), with the threshold clamped between a floor (`*_reject_floor_px`) and the ceiling.
3. **Stop** when a round would remove nothing, when removing would leave fewer than the minimum (`intrinsic_reject_min_views` / `extrinsic_reject_min_pairs`), or after the last allowed solve. In the last two cases, the views or pairs above the threshold of that round stay in the solution.

For intrinsics, the error of a kept view is its residual in the joint fit. A rejected view gets its error from solvePnP against the final intrinsics, so the **Check calibration outliers** dialog can show why it was dropped. For extrinsics, the error is the per-pair error described in the previous section.

The MAD test is *relative*, so the absolute ceiling is what drops clearly bad views or pairs when the whole distribution is poor, within the stop conditions above. The floor prevents over-pruning a good fit. All thresholds are in `config.py`.

**Unreliable results.** When too few views or pairs are under the ceiling, the stop conditions keep them all, and the final RMS error stays above the ceiling. The solve still saves that result, since it may be better than none, but it marks it with `reliable: false` and the reason (`unreliable_reason`). The app then shows a warning, and the calibration report and the dataset statistics mark the result as unreliable in red. Adding or recapturing calibration images is the usual remedy. With our setup, this happened when a single short session with a moving board was calibrated on its own.

### Progress

Each rejection round reports its progress. A full line goes to the terminal (`[calib lwir] iter 3/5 · 268 views · RMS 0.341px`, `[stereo] …`) and a short label to the GUI progress bar. The intrinsic channels report separately, as they solve in parallel. In the `[stereo]` line, RMS is the value that `stereoCalibrate` returns, not the saved per-pair error.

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
