<p align="center">
  <img
    src="../src/frontend/resources/media/banner.png"
    alt="Multispectral Dataset Viewer"
    width="60%"
  />
</p>

# GUI Functionalities

This file is the reference for every panel, menu, and shortcut of the Multispectral Dataset Viewer. To learn the main tasks step by step, start with [GETTING_STARTED.md](GETTING_STARTED.md). Chessboard detection and the calibration solve are described in [CALIBRATION.md](CALIBRATION.md).

The app reviews datasets of long-wave infrared (LWIR) and visible image pairs. A workspace contains collections (groups of datasets) and standalone datasets.

## Workspace Structure

```
workspace/
├── collection1/          # Groups related datasets
│   ├── dataset_a/       # Contains lwir/ and visible/
│   │   ├── lwir/
│   │   │   ├── *.png (images)
│   │   │   └── *.yaml (metadata)
│   │   └── visible/ (same structure as lwir)
│   └── dataset_b/
└── standalone_dataset/   # Dataset without collection
```

A standalone dataset is handled as a collection with a single dataset. The workspace root is never treated as a collection, so it never opens in the dataset tab.

## Main Window Layout

The window has two tabs, "Workspace view" and "Dataset / Collection view". Each tab shows a title at the top left and its action buttons at the top right, with the main view below. A logo button at the right end of the tab bar opens the About dialog.

While a background operation runs, a footer row above the status bar shows a progress bar and its cancel button on the right. The status bar shows status messages on the left and the base name of the current image on the right.

## Workspace Tab

Until a workspace is chosen (on the first launch, or if the saved workspace no longer exists), the tab shows a start screen with the banner, a short explanation, an "Open workspace…" button, and a link to the getting started guide. The status bar shows the same hint, and the Workspace menu actions ask you to open a workspace first. Once a workspace is open, the app reopens it at every launch.

The title reads "Workspace: {workspace path}". To open a collection or dataset, select its row and click "Open selected" at the top right; the app then switches to the "Dataset / Collection view" tab. Double-clicking a row does not open it.

The table has one row per collection and dataset, plus a "Workspace total" row. Datasets inside a collection are indented under it. The columns are:

- **Dataset**: name of the collection or dataset.
- **Pairs**: number of image pairs.
- **Deleted**: number of pairs already moved to the trash (the `to_delete` folder).
- **Delete Reasons**: the deleted pairs, broken down by tag reason.
- **Tagged to delete**: pairs tagged for deletion, on two lines ("Manual: N (…)" and "Auto: N (…)"), each broken down by tag reason.
- **Labels**: total number of labels. The count is read from disk on the first scan and cached.
- **Calibration**: calibration candidates, on two lines, "Manual: N (both a, partial b, none c, k interp)" and "Auto: …". The *both*, *partial*, and *none* counts cover the candidates with a chessboard found in both channels, in one, or in neither. The *interp* count covers the candidates whose corners were interpolated.
- **Sweeps**: the sweeps already run ("Duplicates", "Quality", and "Patterns", each with ✓ or –).

Ctrl+C copies the selected row to the clipboard as tab-separated text. The table refreshes after changes such as tagging, deleting, or restoring images, marking calibration candidates, and running sweeps.

Under the table, the "Dataset Notes:" box reads and writes a free-text note for the selected collection or dataset. When some folders are skipped because their name is reserved for internal use, a dismissible banner above the table lists them.

## Dataset/Collection Viewer Tab

This tab inspects the loaded dataset or collection. Its title reads "Collection: {name}" or "Dataset: {name}", and the window title shows the position of the current image in the list.

### Image Display

The LWIR and visible images appear side by side. Each takes half of the width, whatever its resolution (the two resolutions can differ).

**Stereo alignment modes** (they need an extrinsic calibration, and without one the mode falls back to "Disabled"):
- **Full View**: each image keeps its original aspect ratio, with no cropping.
- **FOV Focus**: centers on the LWIR field of view (FOV) projected onto the visible image.
- **Max Overlap**: crops both images to the largest region the two cameras share.

[Stereo Alignment: Technical Details](#stereo-alignment-technical-details) describes the geometry and the parallax correction.

**Zoom and pan**:
- Ctrl+mouse wheel zooms in and out. The plain wheel scrolls.
- Dragging with the left button pans the image, except in manual labeling mode, where it draws a box.
- Both views zoom and pan together.

**Information drawn on the images**:
- A colored border shows the delete tag or the calibration mark. A delete tag also draws an X across the whole image.
- Text in the upper-right corner names the tag in the same color, with the prefix "Auto" for automatic tags or "Manual" for manual ones (such as "Auto: Duplicate").
- On calibration candidates, the detected corners are drawn, and the intrinsic and extrinsic reprojection errors appear below the tag text. An error flagged as an outlier is shown in red.

*View › Show image info overlay* (a toggle, saved between sessions) turns this information on and off. When it is off, the tag text, calibration markers, corners, and reprojection errors are hidden. The grid and the labels stay visible, since they have their own options. This helps take screenshots without clutter.

Under each image, a text box shows the image metadata in YAML. Below it, a stats panel summarizes the dataset, such as the tagged images and the calibration candidates, and updates as changes are made.

### Tagging System

Images can be tagged for deletion automatically (by sweeps) or by hand. The tag reasons, with their names in the UI, are:

- **Missing pair**: one image of the pair does not exist. These pairs are tagged automatically when a dataset loads.
- **Duplicate**: identical or almost identical images.
- **Blurry**: the image is out of focus.
- **Motion blur**: blur caused by camera or subject movement.
- **Sync mismatch**: the LWIR and visible images are not synchronized.
- **Pattern match**: the image matches one of the unwanted patterns in `config/patterns/`.
- **Manual delete**: generic manual deletion.

Apply tags with the keyboard shortcuts or the right-click menu. An image carries one delete tag at most. Marking an image as a calibration candidate is independent of its delete tag.

### Navigation & Controls

**Buttons** (top right of the tab):
- "×5" back: go back five images.
- "Previous": previous image.
- "Go to…": jump to an image number.
- "Next": next image.
- "×5" forward: go forward five images.
- "Delete selected (N)": move the N tagged pairs to the trash, after a confirmation.

**Keyboard shortcuts**:

| Key | Action |
|-----|--------|
| ← / → | Previous / next image |
| Space | Next image |
| Shift+← / Shift+→ | Jump five images back / forward |
| Ctrl+G | Open the "Go to image" dialog |
| Ctrl+mouse wheel | Zoom in or out |
| Del | Toggle the "Manual delete" tag |
| D, B, M, S, P | Toggle the "Duplicate", "Blurry", "Motion blur", "Sync mismatch", or "Pattern match" tag. Ctrl+Shift+D, B, M, S, and P do the same. |
| C | Toggle the calibration candidate mark. Ctrl+Shift+C does the same. |
| Ctrl+Shift+R | "Re-run calibration detection" on the current image (only on calibration candidates) |
| Shift+A / Shift+D | Parallax correction −1 / +1 px horizontally (only with stereo alignment on) |
| Shift+W / Shift+S | Parallax correction −1 / +1 px vertically (only with stereo alignment on) |
| Ctrl+L | Toggle "Manual labelling mode" |
| Ctrl+Shift+L | Toggle "Auto labelling mode" |
| Esc | Cancel the box being drawn in manual labeling mode |
| F11 | "Toggle full screen": maximize or restore the window. The title bar stays visible. |
| Ctrl+S | "Save current status" |
| Ctrl+E | "Export…" |
| Ctrl+H | "See help" |
| Ctrl+Q | "Exit" |
| Ctrl+C | Copy the selected row of the workspace table |

A tag key replaces the current tag of the image, and pressing the same key again removes it.

### Automated Sweeps

Sweeps detect delete candidates automatically. *Workspace › Detect delete candidates* runs them over every dataset of the workspace, and *Dataset › Detect delete candidates* over the loaded dataset or collection. Tags set by a sweep are recorded as automatic, and tags set by hand as manual.

### Context Menus (Right-Click)

**Image viewer** (right-click on an image outside the labeling modes):
- "Previous image" and "Next image".
- One checkable entry per tag reason ("Manual delete", "Duplicate", "Blurry", "Motion blur", "Sync mismatch", "Missing pair", and "Pattern match"). The current tag appears checked.
- "Mark as calibration candidate" (checkable).
- "Re-run calibration detection" (Ctrl+Shift+R), only on calibration candidates.
- "Enter manual labelling mode" and "Enter auto labelling mode".
- "Copy image path" › "LWIR path" or "Visible path".

**Labeling modes** (right-click on an image while a labeling mode is on):
- For the label under the cursor: "✓ Accept label" (only for pending AUTO labels), "Edit label", and "Delete label". Each entry shows the class, its class-specific attributes, and, for pending AUTO labels, the detection confidence as a percentage.
- When several labels overlap at the click point, those entries become submenus with one item per label, such as "Edit label (N overlapping)".
- "✓ Accept all labels on this image", when the image has pending AUTO labels.
- "Switch to auto labelling mode" or "Switch to manual labelling mode", and "Exit manual labelling mode" or "Exit auto labelling mode".
- "Cancel".

"Delete label" removes the label at once. The edit dialog also has a "Delete" button, which asks for confirmation.

## Menu Structure

The menu bar holds, in order, the File, Workspace, View, Dataset, Calibration, Labelling, and Help menus.

### File Menu

- "Save current status" (Ctrl+S).
- "Open Workspace Config…": opens `.workspace_config.yaml` in the system's default editor.
- "Export…" (Ctrl+E): see [Dataset Export](#dataset-export).
- "Exit" (Ctrl+Q).

### Workspace Menu

The entries that change datasets (sweeps, untag, delete, restore, and reset) first save the pending changes of the open dataset or collection. Afterwards, the app reads it again and stays on the same image, so the dataset tab shows the result. A sweep or a workspace reset runs in the background. Until it ends, the open dataset is closed and the image views show "Workspace operation in progress…". A dataset that the operation is changing does not open in the meantime. It opens when the operation ends.

- "Open workspace…".
- "Refresh workspace".
- "Detect delete candidates" › "Run Duplicates sweep", "⚠ Run Blur/motion sweep (experimental)", "Run Patterns sweep", "Run Missing pairs sweep", and "Run all sweeps…".
- "Untag delete candidates" › "Untag all…", or one reason (blurry, motion blur, sync mismatch, missing pair, duplicates, or pattern match).
- "Delete marked" › "Delete all marked…", or one reason (same list).
- "Restore from trash" › "Restore all…", or one reason (same list). An entry for one reason brings back only the pairs that were moved to the trash with that reason, with their companion files. The other trashed pairs stay in the trash.
- "Clear empty dataset folders": asks for a root folder, lists the dataset folders under it that have no images, and deletes them permanently after confirmation. A dataset with images in its trash (`to_delete`) is not considered empty.
- "Default Calibration" › "Set from current dataset…", "Clear default calibration", and "Show calibration info…". The default calibration is used for datasets that have none of their own.
- "Label report…": label statistics aggregated over all datasets of the workspace.
- "Reset selected dataset (dangerous)…" and "Reset workspace (dangerous)…": the same reset as "Reset dataset (dangerous)…" in the [Dataset Menu](#dataset-menu), on the dataset selected in the table or on every dataset of the workspace.

### View Menu

- "Undistort images": shows the images corrected for lens distortion. It needs calibration data.
- "Show Grid" › "Off", "Thirds", or "Detailed (9×9)".
- "Stereo Alignment" › "Disabled", "Full View", "FOV Focus", or "Max Overlap", then "Apply Parallax Correction" (checkable, on by default) and "Reset Parallax". See [Parallax Correction in the Application](#parallax-correction-in-the-application).
- "Labels display" › "Show labels" and "Show projected labels" (labels projected from the other channel).
- "Show image info overlay": see [Image Display](#image-display).
- "Filter": sets the images that navigation goes through. Only one filter is active at a time.
  - "Show all images".
  - Calibration filters: "Calibration candidates", "Calibration with both detections", "Calibration with single detection", and "Calibration without detections".
  - Delete filters: "Delete candidates", "Delete (manual)", "Delete (duplicate)", "Delete (blurry)", "Delete (motion)", "Delete (sync)", "Delete (missing pair)", and "Delete (pattern)".
- "Toggle full screen" (F11).

### Dataset Menu

- "Load collection...": switches to the "Workspace view" tab and refreshes the table. It does not open a folder picker. Open a collection or dataset from the table instead.
- "Load recent" › the recently opened datasets and collections.
- "Detect delete candidates" › "Run duplicate sweep", "⚠ Run blur/motion sweep (experimental)", and "Run pattern sweep". The missing-pair sweep is only in the Workspace menu, as missing pairs are already tagged when a dataset loads.
- "Untag delete candidates" › "Untag all", or one reason (blurry, motion blur, sync mismatch, missing pair, duplicates, or pattern match).
- "Delete marked" › "Delete selected pairs" (every tagged pair), or one reason (same list).
- "Restore from trash" › "Restore all", or one reason (same list). As in the Workspace menu, an entry for one reason restores only the pairs that were moved to the trash with that reason. With a collection open, it restores the trash of each dataset in the collection. A dataset whose pairs are all in the trash still opens, with no image to show, so that its pairs can be restored. Restored pairs go back to the subfolder they came from.
- "Reset dataset (dangerous)…": restores the trashed images, clears all marks, removes the computed calibration (`calibration_intrinsic.yaml` and `calibration_extrinsic.yaml`), and wipes the cached state. The labels and the detected chessboard corners (`calibration/`) are kept, so the images with corners stay calibration candidates. Type the dataset name to confirm.

### Calibration Menu

These operations work on the images marked as calibration candidates. The [detection pipeline](CALIBRATION.md#detection-pipeline) and the [calibration solve](CALIBRATION.md#calibration-solve) are described in CALIBRATION.md.

- "Auto search calibration candidates…": looks for a chessboard in every image not tagged for deletion. The images where it finds one become calibration candidates. The "Re-detect already-marked images (clears existing corner data)" checkbox also runs detection again on the current candidates.
- "Detect chessboards": runs corner detection on all calibration candidates. With no candidates, it offers to run the auto search.
- "Compute calibration matrices": solves the LWIR and visible intrinsics. A popup first caps the number of views per channel, or keeps them all with "Use all" (see [View cap and priority selection](CALIBRATION.md#view-cap-and-priority-selection)).
- "Compute extrinsic transform": estimates the stereo transform between the two cameras. The same popup caps the number of pairs.
- "Check calibration outliers": dialog with the reprojection error of each image. Automatic outlier candidates are highlighted in red, and checkboxes choose the images that take part in each calibration.
- "Check calibration report": matrices, reprojection errors, chessboard coverage, distortion maps, pattern pose diversity, and export options. A result whose error stays above the outlier ceiling is marked **Unreliable** in red with the reason, both here and in the dataset statistics, and a warning appears when the solve finishes (see [CALIBRATION.md](CALIBRATION.md#outlier-rejection-shared)).
- "Export calibration debug overlays": for the current image only, writes `{dataset}/_calibration_debug/{base}_{channel}_debug.png` with the detected corners drawn.
- "Import calibration data": loads a calibration from external files.

### Labelling Menu

These tools label images for object detection. The menu entries, in order, are:

- "Configure model…": choose the detection model from a list of six. The list has Grounding DINO (base or tiny), YOLO26 (large or small), a custom YOLO `.pt` file, and an ensemble of Grounding DINO base and YOLO26 large that fuses overlapping boxes by IoU. A file dialog opens only for the custom model. Grounding DINO and the ensemble need a labels YAML first.
- "Configure labels YAML…": choose the YAML that defines the object classes, colors, and attributes. A copy is saved at the workspace root as `labels_config.yaml`.
- "Reload labels config from source": reads the source labels YAML again and updates the workspace copy.
- "Run labelling on current": runs detection on the current image.
- "Run labelling on dataset…": runs detection on all images of the dataset, in the detection channel. With a collection open, it runs on the images of every dataset in it, and each dataset keeps its own labels.
- "Clear labels for current": removes all labels of the current pair, in both channels.
- "Manual labelling mode" (Ctrl+L): draw boxes with crosshair guides. Press, drag, and release to draw a box. A "New Label" dialog then opens to pick the class (with autocomplete) and its attributes. Right-click to edit or delete labels (see [Context Menus](#context-menus-right-click)).
- "Auto labelling mode" (Ctrl+Shift+L): detection runs on every image you navigate to. New labels stay pending (AUTO) until accepted. On detected labels, the truncation attribute is set automatically when a box edge lies within 2% of the image border.
- "Detection channel: VISIBLE" or "Detection channel: LWIR": switches the channel used for detection.
- "Inter-frame label attribute propagation" (checkable, on by default): fills label attributes from adjacent frames with IoU matching and sparse optical flow. It needs sequential images.
- "Label report…": dialog with the label statistics of the current dataset or collection. It shows the total number of labels, the labeled images, the counts per channel and per source, and the counts per class with their attribute distributions. A 2×2 chart grid (class histogram, box overlay, box center heatmap, and box width × height heatmap) can be filtered by class. `.labels_summary_cache.yaml` speeds up reloading.

**Label acceptance**:
- Pending AUTO labels are drawn with a dash-dot border and a " ⟳" suffix. Projected labels (from the other channel) are drawn with a dashed border and a " [P]" suffix. Accepted (REVIEWED) and manual labels have a solid border.
- Accept labels from the right-click menu, one at a time or with "✓ Accept all labels on this image".
- Editing an AUTO label accepts it.
- AUTO labels are not written to disk until accepted. Only REVIEWED and MANUAL labels are saved.

With "Show labels" on, boxes appear on the images with their class name and color. The overlay text shows only class-specific attributes. Universal attributes, such as occlusion and truncation, are hidden.

### Help Menu

- "See help" (Ctrl+H): opens a help window that describes the panels, context menus, menu options, keyboard shortcuts, and contact information.
- "About…": opens the About dialog, as the logo button does.
- "Report a problem…": builds the diagnostic bundle `reports/report_<version>_<timestamp>.zip` inside the repository folder. A message box then shows its location, asks to email it to the maintainer, and offers an "Open folder" button.

The bundle holds the session logs (the current one and the previous one), `logs/faulthandler.log` (the traceback of a native crash), and system information: app version and commit, operating system, Python, Qt and the display session (X11 or Wayland), CPU count and memory, the installed versions of the main libraries, and the installed packages whose version differs from `requirements.lock`.

Reports are also created without the menu:
- On an unexpected error, the app writes `reports/crash_<version>_<timestamp>.zip` with the traceback and shows an "Unexpected error" message with its location. The app keeps running. The same error raised again in the session creates no new report.
- If the previous session did not close normally (a crash, a freeze closed from outside, or the system ending the process for lack of memory), the next start asks "The previous session did not close normally." and offers "Create report", which builds a report with that session's log.
- If the app does not start at all, `./scripts/make_report.sh` builds the same report from the terminal.

## Stereo Alignment: Technical Details

### FOV Projection

The LWIR and visible cameras have different fields of view (FOV). The LWIR
FOV is smaller and represents a sub-region of the visible image. To show both
images side by side with consistent spatial correspondence, the system computes
where each LWIR pixel projects onto the visible image using stereo calibration.

The mapping uses the **extrinsic calibration** (rotation **R** and translation
**T** from LWIR to visible) together with the **intrinsic matrices** (K_lwir,
K_vis) of both cameras.

#### Homography via stereo rectification

`cv2.stereoRectify` is called with `CALIB_ZERO_DISPARITY` to compute
rectification transforms $R_1$, $R_2$ and new projection matrices $P_1$, $P_2$.
From these, the per-camera homographies are:

$$
H_1 = P_1^{3\times3} \cdot R_1 \cdot K_{\text{lwir}}^{-1} \qquad \text{(LWIR} \to \text{rectified)}
$$

$$
H_2 = P_2^{3\times3} \cdot R_2 \cdot K_{\text{vis}}^{-1} \qquad \text{(Visible} \to \text{rectified)}
$$

The combined LWIR → Visible mapping is:

$$
H = H_2^{-1} \cdot H_1
$$

This homography assumes **infinite scene depth** (equivalent to a pure
rotation between cameras).

### Parallax and Finite Depth

For objects at a finite depth $d$, the cameras see them from slightly different
viewpoints due to the physical baseline separation. This causes a residual
translation (parallax) that the infinite-plane homography does not capture.

The plane-induced homography for a fronto-parallel plane at depth $Z$ (in
calibration units, that is, chessboard squares) is:

$$
H_Z = K_{\text{vis}} \left( R + \frac{T \, n^\top}{Z} \right) K_{\text{lwir}}^{-1}
$$

where $\mathbf{n} = [0,\, 0,\, 1]^\top$ (fronto-parallel normal). The parallax
residual relative to the infinite-depth homography is:

$$
\Delta H = H_Z - H_\infty = \frac{1}{Z} \, K_{\text{vis}} \, T \, n^\top \, K_{\text{lwir}}^{-1}
$$

For a point $\mathbf{p}$ in the LWIR image, the pixel shift in the visible
image simplifies to:

$$
\Delta \mathbf{p} = \frac{K_{\text{vis}} \, T}{Z}
$$

(the scalar $n^\top K_{\text{lwir}}^{-1} \mathbf{p}$ equals 1 for any normalized point).

#### Conversion to physical units

The translation $T$ is expressed in **chessboard-square units** (the
calibration grid has unit square size). To convert depth from meters to
square units:

$$
Z = \frac{d}{s}
$$

where $s$ is the physical square side length in meters. Substituting:

$$
\Delta \mathbf{p} = \frac{K_{\text{vis}} \, T \cdot s}{d}
\qquad \Rightarrow \qquad
|\Delta| = \frac{\lVert \mathbf{e}_{xy} \rVert \cdot s}{d}
$$

The **direction** of the shift in pixel space is the 2D part of the
epipole $\mathbf{e} = K_{\text{vis}} \, T$, which is determined entirely by
the calibration.

The **magnitude** depends on three quantities:

| Symbol | Meaning | Typical value |
|--------|---------|---------------|
| $\lVert\mathbf{e}\rVert$ | Epipole norm (pixels) | 50–500 px |
| $s$ | Square size (meters) | 0.020–0.060 m |
| $d$ | Scene depth (meters) | 10–100 m |

#### Residual error at other depths

If the correction is tuned for a reference depth $d_0$, the residual error at
depth $d$ is:

$$
\varepsilon = \lVert\mathbf{e}\rVert \cdot s \cdot \left| \frac{1}{d} - \frac{1}{d_0} \right|
$$

For typical urban scenes (baseline ~5 cm, $f \approx 500$ px) with $d_0 = 10$ m
(approx. $\lVert\mathbf{e}\rVert \cdot s \approx 24$ px·m):

| Object depth | Residual error |
|--------------|----------------|
| 5 m | ~2.4 px |
| 8 m | ~0.6 px |
| 15 m | ~0.8 px |
| 20 m | ~1.2 px |
| 50 m | ~1.9 px |
| 100 m | ~2.2 px |

A shorter reference depth tightens the alignment for nearby objects at the
cost of accuracy at long range. Tune $d_0$ to the depth band that matters
most for the use case.

### Parallax Correction in the Application

The correction is a pair of independent pixel offsets, one horizontal
(`parallax_h`) and one vertical (`parallax_v`). It is applied as a
translation matrix pre-multiplied onto $H$:

$$
H_{\text{adj}} = \begin{bmatrix} 1 & 0 & \Delta x \\ 0 & 1 & \Delta y \\ 0 & 0 & 1 \end{bmatrix} \cdot H
$$

where $\Delta x$ = `parallax_h` and $\Delta y$ = `parallax_v`.

#### Automatic value

When a stereo alignment mode is selected and the correction is exactly
(0, 0), the app computes it from the calibration for a default depth of
**10 m** (`default_parallax_depth_m` in `config.py`):

$$
[\Delta x,\, \Delta y] = \frac{\mathbf{e}_{xy} \cdot s}{d}
$$

The square size $s$ is looked up in the same order as the export: the value
stored in the intrinsic calibration YAML (the one the calibration was computed
with), then `square_size_mm` in the workspace config, then
`chessboard_square_size_mm` in `config.py` (default 60 mm). Only if all of them
are missing, a dialog asks for the value in millimeters and saves it to the
workspace config.

"Reset Parallax" sets the correction back to (0, 0) and, while alignment is
on, computes the automatic value again. "Apply Parallax Correction" turns the
correction on or off without changing the stored values.

#### Manual fine-tuning

Each key adjusts one axis by 1 px. The keys work only while a stereo alignment
mode is on.

| Key | Action |
|-----|--------|
| Shift+A | −1 px horizontal |
| Shift+D | +1 px horizontal |
| Shift+W | −1 px vertical |
| Shift+S | +1 px vertical |

After each change, a status message shows the new values.

The correction is a global app preference, stored in
`~/.config/multispectral_viewer/cache.yaml` together with a fingerprint of the
calibration it was computed or tuned for (stereo translation, visible camera
matrix, and square size). Fine-tuning is kept while that calibration stays the
same, such as across datasets that share the workspace default calibration.
When a dataset or collection with a different calibration loads, or a new
calibration is computed, the correction starts again from the automatic value.

The same correction is applied to **label projection** between channels, so
that boxes projected from visible to LWIR (or the reverse) stay consistent
with the visual alignment.

## Dataset Export

*File › Export…* (Ctrl+E) opens the "Export Dataset" dialog, which writes a
transformed copy of the workspace, or part of it, to disk. The export reuses
the calibration, homography, and box-projection code of the GUI. The parallax
value is the exception: see the "Parallax correction" option below.

### Dialog options

- **Output directory**: the parent folder for the export. The export creates
  `{workspace_name}_export/` inside it and reproduces the workspace
  hierarchy under it.
- **Datasets to export**: a tree with checkboxes, plus "Select all",
  "Deselect all", and "Invert selection" buttons. The "Status" column shows
  `✓ calibration` or `no calibration` for each dataset. With FOV alignment
  on, datasets without calibration are skipped. A dialog lists them and asks
  for confirmation before the export starts.
- **Channels**: `LWIR`, `Visible`, or both. With only one channel, the
  alignment options are disabled.
- **Transforms** (all on by default):
  - **Undistort (intrinsic calibration)**: undistorts each channel with its
    own K and D (`cv2.initUndistortRectifyMap` followed by `cv2.remap`),
    then crops the result to the area with valid pixels. This also applies
    to single-channel export.
  - **FOV alignment (extrinsic calibration)**: aligns the two channels by
    cropping both images to their overlap (see **Max-overlap crop** below)
    and resizing the crops. No projective warp is applied to the images.
    Available only when both channels are exported.
  - **Parallax correction**: adds the depth-based pixel shift to the
    homography. The export computes the shift for each dataset from its own
    calibration at `default_parallax_depth_m`. It does not use the value
    tuned in the GUI.
- **Resolution** (when both channels are exported):
  - **Upsample to largest**: the output takes the size of the visible crop,
    and the LWIR crop is upsampled to match.
  - **Downsample to smallest**: the output takes the size of the LWIR crop,
    and the visible crop is downsampled to match.
- **Max-overlap crop**: with alignment on, both exported channels are
  cropped to the axis-aligned bounding box of the LWIR FOV projected into
  the visible frame, intersected with the valid area of the visible image.
  This crop is always applied (it has no toggle), and it removes the black
  out-of-FOV regions in most cases. Full coverage of both channels at every
  pixel has not been verified.
- **Labels**: only `manual` and `reviewed` labels are exported, and `auto`
  labels are dropped. Each exported image gets the **union** of both
  channels' labels. Its own labels follow the same crop, and the labels of
  the other channel are projected into its frame with the same homography
  when a calibration exists. The output uses the project's YAML format,
  with one file per image at `labels/{lwir,visible}/{base}.yaml`.

### Single-channel export

When only one channel is checked, the images are not aligned with each other,
and only undistortion (with its crop) is applied if requested. Labels from the
other channel are projected into the exported channel's frame when a
calibration exists. Without a calibration, they are left out.

### Images marked for deletion

Pairs tagged in `.image_labels.yaml` are left out of the export. To remove them
from disk too, delete them with the usual workflow before exporting.

### Provenance: `.export_info.yaml`

The export writes this file at its root. It contains:

- Metadata: the write time, the app version, and the source workspace path.
- The parameters: channels, transforms (on or off), resolution mode, and
  label sources.
- Totals and per-dataset stats: image counts, label counts, and skip reasons.
- A calibration snapshot of the first dataset processed: intrinsics,
  distortion, extrinsic R and T, square size, and the 3×3 export homography
  when there is one.
- `cancelled: true` if the export was cancelled.

External tools can read the calibration and the parameters from this file
without re-running the calibration pipeline.

## Data Persistence

All data persists on disk. Each dataset keeps its own files, and the workspace
and the app keep a few more.

In each dataset folder:

- **`.image_labels.yaml`**: delete tags, calibration marks, overrides, archived entries, sweep flags, and the dataset note.
- **`.summary_cache.yaml`**: stats summary for fast loading of the workspace table.
- **`calibration/*.yaml`**: detected corners and image sizes, one file per image.
- **`calibration_intrinsic.yaml`** / **`calibration_extrinsic.yaml`**: clean calibration matrices (exportable).
- **`.calibration_errors_cached.yaml`**: per-view reprojection errors (hidden cache).
- **`.labels_summary_cache.yaml`**: label summary statistics for fast report loading.
- **`.stereo_alignment.yaml`**: write-only export of the active LWIR→Visible homography (including the parallax shift) and the parameters that produced it. It is refreshed whenever the parallax changes or a dataset with calibration loads, and the GUI never reads it back. External tools can use it to apply the same alignment without re-running the calibration pipeline.
- **`labels/{channel}/{base}.yaml`**: labels in YAML, one file per image and channel. Only manual and accepted labels are saved.

At the workspace root:

- **`.workspace_config.yaml`**: workspace settings (default calibration paths and chessboard square size).
- **`labels_config.yaml`**: copy of the labels YAML chosen with "Configure labels YAML…".

For the app as a whole:

- **`~/.config/multispectral_viewer/cache.yaml`**: app preferences, such as the view options, the stereo alignment mode, and the parallax correction, plus the recently opened datasets.

Data ownership follows the hierarchy. Datasets produce and store the data, collections aggregate it, and the workspace coordinates. Collections and the workspace store little of their own and mostly read the aggregated data from below.

Each dataset updates its own cache files. To limit write operations, a timer writes the pending changes once the dataset has gone about two seconds without changes.

## Progress Tracking & Concurrency

Long-running operations run in background threads, so the GUI stays responsive.

**Progress display**:
- While an operation runs, the footer row above the status bar shows a progress bar and a cancel button that stops the operation.
- Status messages appear on the left of the status bar, such as "Workspace changes pending save...".
- Calibration solves report each outlier-rejection round, as described in [CALIBRATION.md](CALIBRATION.md#progress).

**Terminal progress bars** (tqdm), during workspace sweeps:
- A `Workspace` bar counts the processed datasets.
- Each dataset in progress has its own bar, labeled `{collection}/{dataset}` (or the dataset name alone for a standalone dataset), which counts its images.

Log messages are written through `tqdm.write`, so they do not break the bars.

**Concurrency**:
- Workspace sweeps process several datasets in parallel. The number of workers is fixed at `max(2, min(4, cpu_count // 2))` and cannot be configured.
- Calibration detection runs in its own pool of `max(2, min(8, cpu_count - 2))` threads.
- The workspace scan uses `max(2, min(6, (cpu_count - 1) // 2))` threads, so it never gets more workers than calibration detection.
- Cache writes are serialized by a lock, so they run one at a time.
