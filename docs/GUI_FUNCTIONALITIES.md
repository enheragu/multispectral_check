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
├── collection2/
│   └── day/              # Nested folders: still part of collection2
│       └── dataset_c/
└── standalone_dataset/   # Dataset without collection
```

A collection can hold its datasets at any depth. The workspace table lists every dataset of a top-level folder under that collection, and the sweeps, reports and workspace operations reach all of them. Folders with a reserved name (`labels`, `suggestions`, `calibration`, `to_delete`, and the others listed in the [README](../README.md#-dataset-expected-structure)) are never taken for datasets, at any depth.

A standalone dataset is handled as a collection with a single dataset. The workspace root is never treated as a collection, so it never opens in the dataset tab.

A dataset folder that also contains other datasets is a collection: the workspace table, the workspace actions, the command-line tools and the collection view all list and process its child datasets only, never the images of the folder itself.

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
- **Labels**: total number of labels. The count is read from disk in the background on the first scan (the column fills in when it is ready) and cached.
- **Calibration**: calibration candidates, on two lines, "Manual: N (both a, partial b, none c, k interp)" and "Auto: …". The *both*, *partial*, and *none* counts cover the candidates with a chessboard found in both channels, in one, or in neither. The *interp* count covers the candidates whose corners were interpolated.
- **Sweeps**: the sweeps already run ("Duplicates", "Quality", and "Patterns", each with ✓ or –).

Ctrl+C copies the selected row to the clipboard as tab-separated text. The table refreshes after changes such as tagging, deleting, or restoring images, marking calibration candidates, and running sweeps. If the workspace folder cannot be read (for example, its disk was unplugged), the table says so instead of listing datasets.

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
- On calibration candidates, the detected corners are drawn, and the intrinsic and extrinsic reprojection errors appear below the tag text. An error above the outlier threshold of the solve is shown in red.

*View › Show image info overlay* (a toggle, saved between sessions) turns this information on and off. When it is off, the tag text, calibration markers, corners, and reprojection errors are hidden. The grid and the labels stay visible, since they have their own options. This helps take screenshots without clutter.

Under each image, a text box shows the image metadata in YAML. Below it, a stats panel summarizes the dataset, such as the tagged images and the calibration candidates, and updates as changes are made. Its tag and calibration counts are the ones of the workspace table, with the same breakdown: each tag counts as manual or automatic by who set it.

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

Removing the tag of one image by hand (its key again, or the right-click menu) is remembered: later sweeps do not tag that image again, until it is tagged by hand. "Untag all" and untag by reason, in the Dataset and Workspace menus, are a reset instead: they record nothing, so a later sweep may tag those images again, except the images whose automatic tag a person had already replaced or removed by hand. Their confirmation says so.

### Automated Sweeps

Sweeps detect delete candidates automatically. *Workspace › Detect delete candidates* runs them over every dataset of the workspace, and *Dataset › Detect delete candidates* over the loaded dataset or collection. Tags set by a sweep are recorded as automatic, and tags set by hand as manual.

The Dataset menu and the Workspace menu run the same sweep code, so they give the same results:

- **Duplicates** compares each image with the images that follow it in the same dataset; in a collection, the last image of one dataset is never compared with the first of the next. Of two images found alike, only the later one is tagged: the first copy stays, so *Delete marked* never takes every copy. A sweep that goes through every image also removes the automatic duplicate tags of images that repeat no earlier one, such as the first copies that versions before 0.12.4 also tagged. It works on an open collection too. Versions before 0.12.0 could miss a pair when the images finished out of order and did nothing on an open collection, so run it again on the datasets that matter.
- **Blur/motion** (⚠ experimental) compares the sharpness and the directional blur of each image with the median and spread of its own dataset, per channel, also in an open collection. It marks nothing in a dataset with fewer than 12 readable images.
- **Patterns** compares each image with the templates in `config/patterns/`. It keeps the tags the images already have, and the Dataset menu sweep can be cancelled. With no template there, it does not run, and says so. It does not tag the pairs deleted while it runs, and it is not recorded as done if pairs are restored meanwhile.
- **Missing pairs** tags the pairs with one image missing, and removes its tag once the pair is complete again (a tag set by hand stays). It also runs every time a dataset or collection loads. When a whole channel has no image or cannot be read (a copy not finished, a disk not mounted), it tags nothing in that dataset, removes the automatic missing-pair tags it had, and is not recorded as done. The app warns when such a dataset opens, and the workspace missing-pair sweep lists it.

A sweep is recorded as done (✓ in the "Sweeps" column) only when it went through every image. The ✓ stays when pairs are restored or images are added later: it covers the images the dataset had at the time, so run the sweep again after adding images. A dataset without pairs (all of them in the trash) stays –. A collection shows ✓ once every dataset with pairs has it. A sweep run on an open collection gives its ✓ to each dataset that it covered whole, as the workspace sweep does.

A cancelled sweep keeps the tags found so far but stays –. An image file that cannot be read (it exists but cannot be decoded) is skipped: the tags found in the other images are kept, but the sweep stays –. With a dataset open, the status bar says how many images failed. A workspace sweep goes on with the dataset's other sweeps and lists each dataset with an incomplete sweep, and its failed images, in the summary at the end.

The numbers that a sweep reports include every image it finds, whether it was tagged before or not, so a second run gives the same numbers. For duplicates, the first copy is left out.

### Context Menus (Right-Click)

**Image viewer** (right-click on an image outside the labeling modes):
- "Previous image" and "Next image".
- One checkable entry per tag reason ("Manual delete", "Duplicate", "Blurry", "Motion blur", "Sync mismatch", "Missing pair", and "Pattern match"). The current tag appears checked.
- "Mark as calibration candidate" (checkable).
- "Re-run calibration detection" (Ctrl+Shift+R), only on calibration candidates.
- "Enter manual labelling mode" and "Enter auto labelling mode".
- "Copy image path" › "LWIR path" or "Visible path".

**Labeling modes** (right-click on an image while a labeling mode is on):
- For the suggestion or label under the cursor: "✓ Accept label" (a pending suggestion), "Edit label" (a label, or a pending suggestion: saving the dialog accepts it with the changes), "✗ Reject label" (a suggestion), and "Delete label" (a label). Each entry shows the class, its class-specific attributes, and, for a suggestion, the detection score as a percentage. See [Suggestions and Review](#suggestions-and-review).
- When several boxes overlap at the click point, those entries become submenus with one item per box, such as "Edit label (N overlapping)" or "✓ Accept label (N pending)".
- "✓ Accept all labels on this image", when the image has pending suggestions.
- "Switch to auto labelling mode" or "Switch to manual labelling mode", and "Exit manual labelling mode" or "Exit auto labelling mode".
- "Cancel".

"Delete label" removes the label at once. The edit dialog also has a "Delete" button, which asks for confirmation. The label under the cursor is found in the view as shown, also with "Undistort images" or a stereo alignment mode on. A suggestion that a detection in the background replaced meanwhile (see "Run labelling on dataset…") is neither accepted nor rejected: the image is redrawn and the status bar says so.

The edit dialog shows the box corners in whole pixels of the view; the box keeps its exact stored position unless a corner is changed. It replaces the label's attributes with the ones it shows: an attribute set back to "—", or a class attribute that the new class does not define, is removed. Attributes filled automatically are highlighted in blue until a person edits or saves them. An attribute whose value an adjacent frame contradicts is marked ⚠ in orange, with the other frame's value in its tooltip; saving the dialog marks that contradiction as checked, so it is not flagged again.

## Menu Structure

The menu bar holds, in order, the File, Workspace, View, Dataset, Calibration, Labelling, and Help menus.

### File Menu

- "Save current status" (Ctrl+S).
- "Open Workspace Config…": opens `.workspace_config.yaml` in the system's default editor.
- "Export…" (Ctrl+E): see [Dataset Export](#dataset-export).
- "Exit" (Ctrl+Q).

### Workspace Menu

The entries that change datasets (sweeps, untag, delete, restore, and reset) first save the pending changes of the open dataset or collection; when that save fails, the app asks what to do (see [Changes that cannot be saved](#changes-that-cannot-be-saved)). Afterwards, the app reads it again and stays on the same image, so the dataset tab shows the result. A sweep or a workspace reset runs in the background. Until it ends, the open dataset is closed and the image views show "Workspace operation in progress…". A dataset that the operation is changing does not open in the meantime. It opens when the operation ends. A dataset that another program has open (see [Concurrent Use](#concurrent-use-dataset-in-use-and-changed-on-disk)), that cannot be locked, whose `.image_labels.yaml` cannot be read, or that was closed without its changes is skipped, and the summary at the end lists it. So does a dataset that could not be opened at all; "Processed" counts only the datasets that the sweeps went through.

Only one operation that moves or rewrites dataset files runs at a time in the app: the entries above, the delete, restore, untag, and reset entries of the Dataset menu, and *Clear empty dataset folders*. One started while another runs is refused with "Operation in progress".

- "Open workspace…".
- "Refresh workspace".
- "Detect delete candidates" › "Run Duplicates sweep", "⚠ Run Blur/motion sweep (experimental)", "Run Patterns sweep", "Run Missing pairs sweep", and "Run all sweeps…".
- "Untag delete candidates" › "Untag all…", or one reason (blurry, motion blur, sync mismatch, missing pair, duplicates, or pattern match). This is a reset: later sweeps may tag those images again (see [Tagging System](#tagging-system)).
- "Delete marked" › "Delete all marked…", or one reason (same list).
- "Restore from trash" › "Restore all…", or one reason (same list). An entry for one reason brings back only the pairs that were moved to the trash with that reason, with their companion files. The other trashed pairs stay in the trash.
- "Clear empty dataset folders": asks for a root folder, lists the dataset folders under it whose deletion loses nothing, with what each holds, and deletes them permanently after confirmation. Such a folder holds only empty folders, the cache files that are rebuilt when a dataset opens, and the `.DS_Store` and `Thumbs.db` files that file browsers leave (listed and deleted with it). An image of any format (also in the trash), a label, metadata, or calibration file, a trash record, a note, a file of another program (such as LiDAR or odometry data, or a README), or a child dataset keeps the folder.
- "Default Calibration" › "Set from current dataset…", "Clear default calibration", and "Show calibration info…". The default calibration is used by the datasets that have none of their own and are in no collection with one (see [Calibration Source](#calibration-source)). It can only be set from a dataset with its own calibration. A broken default (its files missing, or the settings file damaged) is not replaced by anything else: the datasets that use it show it as broken until it is set again or cleared. "Show calibration info…" says what is wrong with it, and "Clear default calibration" also works on it, unless the settings file itself cannot be read; that file is never overwritten.
- "Label report…": label statistics aggregated over all datasets of the workspace.
- "Reset selected dataset (dangerous)…" and "Reset workspace (dangerous)…": the same reset as "Reset dataset (dangerous)…" in the [Dataset Menu](#dataset-menu), on the dataset selected in the table or on every dataset of the workspace.

### View Menu

- "Undistort images": shows the images corrected for lens distortion. It needs calibration data, and it is applied only to images of the size each channel was calibrated at.
- "Show Grid" › "Off", "Thirds", or "Detailed (9×9)".
- "Stereo Alignment" › "Disabled", "Full View", "FOV Focus", or "Max Overlap", then "Apply Parallax Correction" (checkable, on by default) and "Reset Parallax". See [Parallax Correction in the Application](#parallax-correction-in-the-application).
- "Labels display" › "Show labels", "Show projected labels" (labels projected from the other channel), and "Show covered suggestions (debug)" (the suggestions that a label of the same class already covers, see [Suggestions and Review](#suggestions-and-review); saved between sessions).
- "Show image info overlay": see [Image Display](#image-display).
- "Filter": sets the images that navigation goes through. Only one filter is active at a time.
  - "Show all images".
  - Calibration filters: "Calibration candidates", "Calibration with both detections", "Calibration with single detection", and "Calibration without detections".
  - Delete filters: "Delete candidates", "Delete (manual)", "Delete (duplicate)", "Delete (blurry)", "Delete (motion)", "Delete (sync)", "Delete (missing pair)", and "Delete (pattern)".
- "Toggle full screen" (F11).

### Dataset Menu

- "Load collection...": switches to the "Workspace view" tab and refreshes the table. It does not open a folder picker. Open a collection or dataset from the table instead.
- "Load recent" › the recently opened datasets and collections.
- "Detect delete candidates" › "Run duplicate sweep", "⚠ Run blur/motion sweep (experimental)", and "Run pattern sweep". The missing-pair sweep is only in the Workspace menu, as missing pairs are already tagged when a dataset or collection loads.
- "Untag delete candidates" › "Untag all", or one reason (blurry, motion blur, sync mismatch, missing pair, duplicates, or pattern match). As in the Workspace menu, this is a reset.
- "Delete marked" › "Delete selected pairs" (every tagged pair), or one reason (same list). Deleting by reason runs in the background: until it ends, the pairs it moves show "Being moved to the trash (Delete by reason)…" and cannot be labeled or tagged. Opening another dataset or collection meanwhile opens it when the delete ends. Closing the app stops the delete after the pair being moved and keeps the record of the pairs already moved. After a delete or a restore, the viewer stays on the image it showed, or on the nearest one still in the list.
- "Restore from trash" › "Restore all", or one reason (same list). As in the Workspace menu, an entry for one reason restores only the pairs that were moved to the trash with that reason. With a collection open, it restores the trash of each dataset in the collection. A dataset whose pairs are all in the trash still opens, with no image to show, so that its pairs can be restored. Restored pairs go back to the subfolder they came from.
- "Reset dataset (dangerous)…": restores the trashed images, clears all marks, removes the computed calibration (`calibration_intrinsic.yaml` and `calibration_extrinsic.yaml`), and wipes the cached state. The labels, the dataset note, and the detected chessboard corners (`calibration/`) are kept, so the images with corners stay calibration candidates, as automatic candidates with their detection results. A pair that cannot be restored stays in the trash with its tag and corners, so that it can be restored later, and the reset says how many pairs stayed; a delete record that cannot be read is kept too. The dataset stays in the recent list. Type the dataset name to confirm.

### Calibration Menu

These operations work on the images marked as calibration candidates. The [detection pipeline](CALIBRATION.md#detection-pipeline) and the [calibration solve](CALIBRATION.md#calibration-solve) are described in CALIBRATION.md.

- "Auto search calibration candidates…": looks for a chessboard in every image not tagged for deletion. The images where it finds one become calibration candidates. The "Re-detect already-marked images (clears existing corner data)" checkbox also runs detection again on the current candidates.
- "Detect chessboards": runs corner detection on all calibration candidates. With no candidates, it offers to run the auto search.
- "Compute calibration matrices": solves the LWIR and visible intrinsics, with the views that the solve takes (see [Views a solve takes](CALIBRATION.md#views-a-solve-takes)). A channel with fewer than 3 such views is not solved and keeps its calibration, and solving one channel keeps the other. A popup first caps the number of views per channel, or keeps them all with "Use all" (see [View cap and priority selection](CALIBRATION.md#view-cap-and-priority-selection)). The same popup asks for the chessboard square side. It is filled in with the size the solve would save and says where that size comes from: the calibration file, the workspace settings, or the app default. The solve saves the value confirmed in `calibration_intrinsic.yaml`, which comes first when the size is looked up (see [Parallax Correction in the Application](#parallax-correction-in-the-application)), so this is the place to correct a wrong size: a calibration saved by a version before 0.12.3 may give the app default (60 mm) instead of the workspace's size. For a dataset that inherits its calibration, the popup warns that solving gives the dataset its own intrinsic calibration, with no stereo calibration until its extrinsic is computed.
- "Compute extrinsic transform": estimates the stereo transform between the two cameras. The same popup caps the number of pairs. It is refused while the dataset's intrinsics are inherited: compute its intrinsic calibration first, so the whole calibration comes from one place.
- "Check calibration outliers": dialog with the reprojection error of each image, and checkboxes that choose the images that take part in each calibration. An error above the outlier threshold of the solve is shown in red (see [CALIBRATION.md](CALIBRATION.md#outlier-rejection-shared)). To exclude an image, uncheck it: an image unchecked by hand stays excluded. "Rerun intrinsics" and "Rerun extrinsics" solve again with the current checkboxes, and selecting outliers never creates calibration candidates. The automatic outlier flags change only when a solve's result is saved, so a failed or cancelled solve keeps them.
- "Check calibration report": matrices, reprojection errors, chessboard coverage, distortion maps, pattern pose diversity, and export options. A result solved with few views or pairs (fewer than the outlier rejection needs), or whose error stays above the outlier ceiling, is marked **Unreliable** in red with the reason, both here and in the dataset statistics, and a warning appears when the solve finishes (see [CALIBRATION.md](CALIBRATION.md#outlier-rejection-shared)). For a dataset that inherits its calibration, a header names where it comes from and when it was solved, and the charts show the chessboard images of the dataset or collection it was solved from. A broken calibration shows the problem and how to fix it, and an imported one says that it is not saved.
- "Export calibration debug overlays": for the current image only, writes `{dataset}/_calibration_debug/{base}_{channel}_debug.png` with the detected corners drawn.
- "Import calibration data": applies a calibration from one YAML file to the open dataset for this session only; nothing is saved. The file holds every channel's intrinsics under `channels` (as in `calibration_intrinsic.yaml`, with `image_size` per channel) and the stereo transform under `extrinsic` (as in `calibration_extrinsic.yaml`). An import replaces the whole calibration, so a file without both channels or without the extrinsic is refused with a message that explains the format.

#### Calibration Source

A dataset takes its calibration as a whole from one place, never mixed: its own files, else the files of the nearest collection above it that has any, else the workspace default. Calibration files at or above the workspace root are never used. The first place with any calibration file is the source, even when it lacks one of the two files or cannot be read: a broken calibration is shown as broken and is never replaced by the next place. [CALIBRATION.md](CALIBRATION.md#calibration-source) describes the rules.

When the calibration is not the dataset's own, the status bar shows where it comes from ("Calibration: inherited from … (collection)" or "(workspace default)", or "imported for this session"), in red with the problem when it cannot be used. The export dialog and the calibration report use the same wording.

### Labelling Menu

These tools label images for object detection. The menu entries, in order, are:

- "Configure model…": choose the detection model from a list of six. The list has Grounding DINO (base or tiny), YOLO26 (large or small), a custom YOLO `.pt` file, and an ensemble of Grounding DINO base and YOLO26 large that fuses overlapping boxes by IoU. A file dialog opens only for the custom model. Grounding DINO and the ensemble need a labels YAML first.
  - "Suggest attributes with SigLIP 2 (recommended)", ticked by default: the suggestions also get the attribute values that the labels YAML suggests (see `suggest` below). The dialog lists them per channel. The attribute model, SigLIP 2, is downloaded the first time it is needed (about 4.3 GB) and is loaded only for a channel the labels YAML suggests attributes on. Untick it to suggest boxes only. Both choices are saved between sessions.
  - There are three ways to label: the detector alone, the detector with attributes (recommended), or attributes only, for the labels already there ("Suggest attributes for labels…").
  - Before a model loads, the app checks the GPU. Without a usable one, it says why and asks whether to go on with the models on the CPU, which is much slower: no NVIDIA GPU was found, or there is one but CUDA cannot use it, with the reason (the error of the CUDA library and of `nvidia-smi`, such as "Driver/library version mismatch", which usually follows a driver update until the computer restarts). Once you go on, it does not ask again until the app restarts.
- "Configure labels YAML…": choose the YAML that defines the object classes, colors, and attributes. A copy is saved at the workspace root as `labels_config.yaml`. Two optional keys per class tune automatic labelling: `prompt` lists the exact phrases sent to Grounding DINO (`prompt: []` keeps the class for manual labelling only; without the key, the phrases come from the class name, aliases, and sub-type attributes), and `min_confidence` sets the minimum score for that class, below or above the detector default: one number for both channels, or one per channel, such as `{visible: 0.35, lwir: 0.45}` (a channel left out uses the detector default). An enum attribute can have a `suggest` block, which tells the attribute model how to suggest it: `phrases` (the text each option is compared with, for two or more options), `channels`, `min_probability` (of the most likely option) and `min_height` (the box height in pixels). A value is suggested only when the model reaches `min_probability` on a box that high, and only for an attribute that has no value yet. Each Grounding DINO box gets the one phrase it scores highest, so a phrase can belong to only one class: a YAML that gives the same phrase to two classes is rejected with a "Label schema" message, and labelling keeps the schema it had. `source` and `confidence` are fields of every label, never attributes: a YAML that declares them as attributes (older workspace copies did) loads without them, so the edit dialog shows no field for them and does not accept them as extra attributes either.
- "Reload labels config from source": reads the source labels YAML again and updates the workspace copy.
- "Run labelling on current": detects on the current image, in the detection channel, and replaces its suggestions (see [Suggestions and Review](#suggestions-and-review)).
- "Run labelling on dataset…": detects on the images of the open dataset, in the detection channel. With a collection open, it runs on every dataset in it, and each dataset keeps its own suggestions. A dialog first shows the models (the detector, and SigLIP 2 when it suggests attributes on that channel), the number of images, how many already have suggestions (and how many of those come from another model or labels YAML), and how many have labels, and lists the datasets that another program holds, which are skipped. It then asks which images to detect on: "Images without suggestions", "Images with suggestions from another model or schema", or "Every image" (this replaces the suggestions waiting for review). "Propose again the boxes rejected in earlier runs (and the ones saved with another class)" forgets what was reviewed in earlier runs: the rejections and the suggestions saved with another class.
  - The run goes on in the background. The footer shows its progress, and the cancel button stops it before the next image. Each image is redrawn as its suggestions are written. An image that fails is logged and skipped, and the status bar sums up the run at the end.
  - While it runs, "Run labelling on current", "Clear suggestions…", and changing or reloading the model or the labels YAML wait (the status bar says so), auto mode detects nothing, and a second run is refused. It does not start while a detection on the current image is under way. Opening another dataset or closing the app stops it first.
  - It does not start when the labels YAML file changed on disk since it was loaded: reload it first with "Reload labels config from source".
  - `scripts/autolabel_cli.py` runs the same loop from the terminal, for example overnight (see [Command-Line Tools](#command-line-tools)).
- "Suggest attributes for labels…": fills the empty attributes of the labels already there, in the detection channel, with the attribute model. Nothing is detected, and no box is added or changed. A dialog first says how many images have labels that lack an attribute the labels YAML suggests, and which attributes. Only values that meet the `suggest` rules of the labels YAML are filled (see "Configure labels YAML…"). Each one stays highlighted in the edit dialog until someone confirms it, with the model's probability in the tooltip. It runs in the background like "Run labelling on dataset…", with the same progress, cancel button and waits. Labels can be edited meanwhile: a label a person changes while the model looks at it keeps the person's change and gets no suggested value. `scripts/autolabel_cli.py --attributes-only` does the same from the terminal.
- "Clear labels for current": removes all labels of the current pair, in both channels. Like every label change, it is written to disk at once.
- "Clear suggestions…": removes the suggestions of the current image, or of every image of the dataset or collection, in both channels. Labels and the run history are not touched. What a person reviewed is kept, so later runs do not propose it again: the rejected suggestions and the suggestions saved with another class, unless "Also forget the rejected suggestions and the ones saved with another class" is ticked. The cleared images count as images without suggestions: "Run labelling on dataset…" detects them again, and so does auto mode the next time it is turned on.
- "Manual labelling mode" (Ctrl+L): draw boxes with crosshair guides. Press, drag, and release to draw a box. A "New Label" dialog then opens to pick the class (with autocomplete) and its attributes. Right-click to edit or delete labels (see [Context Menus](#context-menus-right-click)).
- "Auto labelling mode" (Ctrl+Shift+L): detects on each image you navigate to that has no suggestions yet in the detection channel, once per image while the mode is on. The suggestions an image already has (from an earlier session, a dataset run, or the command line, reviewed or not) are shown as they are; "Run labelling on current" detects on it again. On detections, the truncation attribute is set automatically when a box edge lies within 2% of the image border.
- "Detection channel: VISIBLE" or "Detection channel: LWIR": switches the channel used for detection.
- "Inter-frame label attribute propagation" (checkable, on by default): after a label change or a detection, fills empty class attributes between the labels of the current image and those of the previous and next frames, in both directions, matching boxes of the same class by IoU and sparse optical flow. It needs sequential images. Only values a person set or confirmed are copied, and only into attributes that have no value: a value set by a person is never changed. When the two frames disagree, the label is flagged ⚠ in the edit dialog instead. Universal attributes (occlusion, truncation) and detection details are never copied, and propagation stays within one dataset of a collection.
- "Labeller name…": the name recorded as the author of everything this app writes in your name: labels, reviews, labelling runs, tags, delete records, calibration candidates, corner files, solves, and exports (see [Label Provenance](#label-provenance)). Left empty, `user@host` is recorded. It is saved between sessions.
- "Label report…": dialog with the label statistics of the current dataset or collection. It shows the total number of labels, the labeled images, the counts per channel and per source, and the counts per class with their attribute distributions. A **Review** table gives, per class, the suggestions by status (pending, accepted, edited, rejected, reclassified, covered), the boxes drawn by hand, and the acceptance rate, (accepted + edited) / (accepted + edited + rejected + reclassified); suggestions of trashed images are left out. A suggestion accepted or edited and then saved with another class counts as *reclassified*, not as accepted or edited: the suggested class was wrong. It measures the detector against the review. A 2×2 chart grid (class histogram, box overlay, box center heatmap, and box width × height heatmap) can be filtered by class. `.labels_summary_cache.yaml` speeds up reloading.

#### Suggestions and Review

The detector never writes labels. What it finds is stored as **suggestions** (`labels/suggestions/<base>.yaml`, both channels of the image in one file) until a person reviews them, and only labels that a person validated go to `labels/<channel>/`. Each suggestion has a status:

- **pending**: waiting for review. It is drawn with a dash-dot border and a " ⟳" suffix.
- **accepted** or **edited**: a person accepted it as it was, or after changes in the edit dialog. It became a `reviewed` label, written at once.
- **rejected**: a person rejected it. Rejections are remembered: a later run that finds the same box (same class, IoU ≥ 0.7) records it as rejected again instead of proposing it, unless the run is told to forget what was reviewed.
- **covered**: a label of the same class already overlaps it (IoU ≥ 0.5), so it is not drawn. A suggestion of another class over a labelled object stays pending: the person label of a rider does not hide the suggested bicycle. A box that a person gave another class (a suggested car saved as a heavy vehicle) is not proposed again either: a later run that finds it with the suggested class (IoU ≥ 0.7 with the reviewed suggestion) records it as covered by that label, unless the run is told to forget what was reviewed. A covered suggestion records the label that covers it and their overlap (IoU). "Show covered suggestions (debug)" draws them, and a covered suggestion can only be rejected.

Review from the right-click menu: accept one suggestion, accept all of the image, edit one (saving accepts it with the changes), or reject one. Deleting a label that was accepted from a suggestion (also with "Clear labels for current") rejects that suggestion, so later runs do not propose it again, together with the later detections of the same box that it covered (same class, IoU ≥ 0.7, found by a later run); the other suggestions that the label covered are pending again. This includes a detection of the same run as the deleted label's suggestion, even one that matches it: it stays pending until the next run, which records it as rejected. Projected labels (from the other channel) are drawn with a dashed border and a " [P]" suffix, and labels (accepted and manual) with a solid border.

With the attribute model on, a suggestion also carries the attribute values it suggested, with their probabilities (`attribute_scores`). Accepting it keeps them as suggested values: they are highlighted in the edit dialog until someone confirms them, and propagation does not copy them before that.

Only the last detection of each image channel is kept: a new one replaces the pending, covered, and accepted entries (the labels stay) and keeps the rejections and the suggestions whose label a person gave another class, unless the run is told to forget them. An image channel whose suggestions came from another model (another detector, or the attribute model turned on, off or changed) or another labels YAML shows "Outdated suggestions: other model or schema" on the image; "Run labelling on dataset…" with "Images with suggestions from another model or schema" detects on them again. The suggestions of trashed images do not count as pending.

Each detection run is recorded in `labels/autolabel_runs.yaml`: when it started and ended, who ran it, from the GUI or the command line, the channel, the model (key, model id, weights revision, and runtime), the labels YAML (file, `schema_version`, and SHA-256), the thresholds, the scope, the images processed and failed, whether it was cancelled, and the attribute model (`attributes: {key, id, revision, runtime}`, only when the run suggested attributes). A run stays recorded while any label or suggestion cites it, including the labels of trashed images. The others are removed when a run ends. Clearing suggestions never removes a run.

#### Label Provenance

Each label records how it was made (`provenance`):

- `created`: when (local time with UTC offset), by whom (the labeller name or `user@host`), with which app version, and how: `manual` (drawn by hand) or `detector` (accepted from a suggestion).
- `modified`: the same for the last change: `manual` for an edit, `propagation` for attributes filled from an adjacent frame, `attribute-model` for attributes filled by "Suggest attributes for labels…".
- `suggestion`, on a label accepted from a suggestion: a copy of where it came from (the run id, the model (`model`, `model_id`, `model_revision`, `runtime`; the run record in `autolabel_runs.yaml` holds the same values as `model: {key, id, revision, runtime}`), the labels YAML `file`, `schema_version`, and `sha256`, the score, the phrase the model matched, when and with which app version it was generated, and `accepted` or `edited`). The label stays traceable after the suggestions are cleared, and in exports.
- `attributes`, when the attribute model suggested some of its values (with the suggestion, or with "Suggest attributes for labels…"): the model (`key`, `id`, `revision`, `runtime`), each value it suggested (`values`) with its probability (`scores`), and when. It keeps what the model proposed even after a person changes a value, so the review can be compared with the model.

Each label file also starts with a header: the app version, the labels YAML `schema_version`, and the time of its last write. Labels written by versions before 0.12.0 have no provenance, and no date is invented for them; the detection details they stored as attributes move to `provenance.suggestion` when they are read. A `confidence` or `source` attribute without the detector's details (saved by 0.12.0 on boxes drawn by hand, with such a YAML) is dropped when the file is read.

**Update every machine before relying on provenance.** Versions before 0.12.0 do not know the suggestions or the provenance fields: they ignore the suggestions, and remove the provenance of a label they edit and of the tags and calibration candidates if they save `.image_labels.yaml`. Versions before 0.12.2 do not know the attribute model's records either: they drop `attribute_scores`, a run's `attributes` and `provenance.attributes` when they rewrite those files (the attribute values themselves stay), and they refuse a labels YAML with per-channel `min_confidence`, such as the repository's 2.1.0. Update every machine that opens the dataset before labelling with this version.

With "Show labels" on, boxes appear on the images with their class name and color. The overlay text shows only class-specific attributes. Universal attributes, such as occlusion and truncation, are hidden.

### Help Menu

- "See help" (Ctrl+H): opens a help window that describes the panels, context menus, menu options, keyboard shortcuts, and contact information.
- "About…": opens the About dialog, as the logo button does.
- "Report a problem…": builds the diagnostic bundle `reports/report_<version>_<timestamp>.zip` inside the repository folder. A message box then shows its location, asks to email it to the maintainer, and offers an "Open folder" button.

The bundle holds the session logs (the current one and the previous one), the newest command-line tool log (`logs/cli_<tool>_<time>.log`), `logs/faulthandler.log` (the traceback of a native crash), and system information: app version and commit, operating system, Python, Qt and the display session (X11 or Wayland), CPU count and memory, whether the labelling models can use the GPU (and why not), the installed versions of the main libraries, and the installed packages whose version differs from `requirements.lock`.

Reports are also created without the menu:
- On an unexpected error, the app writes `reports/crash_<version>_<timestamp>.zip` with the traceback and shows an "Unexpected error" message with its location. The app keeps running. The same error raised again in the session creates no new report.
- If the previous session did not close normally (a crash, a freeze closed from outside, or the system ending the process for lack of memory), the next start asks "The previous session did not close normally." and offers "Create report", which builds a report with that session's log.
- If the app does not start at all, `./scripts/make_report.sh` builds the same report from the terminal, with the same logs.

## Stereo Alignment: Technical Details

### FOV Projection

The LWIR and visible cameras have different fields of view (FOV). The LWIR
FOV is smaller and represents a sub-region of the visible image. To show both
images side by side with consistent spatial correspondence, the system computes
where each LWIR pixel projects onto the visible image using stereo calibration.

The mapping uses the **extrinsic calibration** (rotation **R** and translation
**T** from LWIR to visible) together with the **intrinsic matrices** (K_lwir,
K_vis) of both cameras.

#### Homography of a plane

The mapping between the channels is the homography of a plane facing the
source camera at a depth $d$. `channel_projection.py` builds it, the one place
the viewer, the export and `.stereo_alignment.yaml` take it from:

$$
H_d = K_{\text{vis}} \left( R + \frac{T \, n^\top}{d} \right) K_{\text{lwir}}^{-1},
\qquad \mathbf{n} = [0,\, 0,\, 1]^\top
$$

$R$ and $T$ are the extrinsic from LWIR to visible. $T$ is stored in
chessboard-square units, so the square side $s$ converts it to meters. $H_d$
maps every point at depth $d$ exactly. The visible → LWIR mapping is built the
same way with the inverse extrinsic ($R^\top$, $-R^\top T$), so both
directions are exact for their plane.

Without a depth (parallax correction off, or no square size known), the plane
is at infinity, $H_\infty = K_{\text{vis}} R K_{\text{lwir}}^{-1}$, which is
exact only for distant objects.

The homography relates undistorted pixels, and labels are stored on the raw
images. A projected box is therefore undistorted, mapped and distorted again
with the target camera's lens. Points along its sides are mapped, not only its
corners, because the lens bends straight edges. This keeps boxes exact in the
image corners too, where the LWIR lens bends most. The image alignment does
not do this: it applies the homography to the images as displayed.

### Parallax and Finite Depth

An object at a depth $d'$ other than the plane's lands off by the parallax
between the two depths. Near the image center, the error in the target image is
about

$$
\varepsilon \approx f \, B \left| \frac{1}{d'} - \frac{1}{d} \right|
$$

where $f$ is the target camera's focal length in pixels and $B$ the baseline.
For example, in the LWIR image of the DatasetUMH rig ($f \approx 1460$ px,
$B \approx 3.7$ cm) with $d = 10$ m:

| Object depth | Error in the LWIR image |
|--------------|-------------------------|
| 2 m | ~22 px |
| 3 m | ~13 px |
| 5 m | ~5 px |
| 20 m | ~3 px |
| Infinity | ~5 px |

A shorter reference depth tightens the alignment for nearby objects at the
cost of accuracy at long range.

### Parallax Correction in the Application

"Apply Parallax Correction" (on by default) maps through the plane at
**10 m** (`default_parallax_depth_m` in `config.py`). Turned off, it maps
through the plane at infinity.

The square size $s$ is looked up in the same order as the export: the value
stored in the intrinsic calibration YAML (the one the calibration was computed
with), then `square_size_mm` in the workspace config, then
`chessboard_square_size_mm` in `config.py` (default 60 mm). "Compute
calibration matrices" asks for it and saves it in the intrinsic YAML. Only if
all of them are missing, turning a stereo alignment mode on asks for the value
in millimeters and saves it to the workspace config.

#### Manual fine-tuning

Each key moves an offset by 1 px in the visible image: it is added after the
LWIR → visible mapping and removed before the visible → LWIR one. The keys
work only while a stereo alignment mode is on.

| Key | Action |
|-----|--------|
| Shift+A | −1 px horizontal |
| Shift+D | +1 px horizontal |
| Shift+W | −1 px vertical |
| Shift+S | +1 px vertical |

After each change, a status message shows the new offset. "Reset Parallax"
sets it back to (0, 0).

The offset is a global app preference, stored in
`~/.config/multispectral_viewer/cache.yaml` together with a fingerprint of the
calibration it was tuned for (stereo pose, both camera matrices, and square
size). It is kept while that calibration stays the same, such as across
datasets that share the workspace default calibration. When a dataset or
collection with a different calibration loads, or a new calibration is
computed, the offset goes back to (0, 0).

The same mapping is applied to **label projection** between channels, so
that boxes projected from visible to LWIR (or the reverse) stay consistent
with the visual alignment.

## Dataset Export

*File › Export…* (Ctrl+E) opens the "Export Dataset" dialog, which writes a
transformed copy of the workspace, or part of it, to disk. The export reuses
the calibration, homography, and box-projection code of the GUI. The parallax
fine-tuning is the exception: see the "Parallax correction" option below.

### Dialog options

- **Output directory**: the parent folder for the export. The export creates
  `{workspace_name}_export/` inside it and reproduces the workspace
  hierarchy under it. When that folder already holds an earlier export of
  the app, or one that was interrupted, the dialog asks before replacing it,
  and the export first deletes only that export's images and label files.
  A folder that holds any other file is refused: choose another output
  directory.
- **Datasets to export**: a tree with checkboxes, plus "Select all",
  "Deselect all", and "Invert selection" buttons. The "Calibration" column
  shows the calibration each dataset uses, with the same wording as the
  status bar ("own calibration", "inherited from … (collection)", "inherited
  from … (workspace default)", or "no calibration"; see
  [Calibration Source](#calibration-source)). A calibration that cannot be
  used is shown in red, with the problem in the tooltip. Undistortion needs
  the intrinsic calibration, and FOV alignment needs the intrinsic and the
  extrinsic. A checked dataset whose calibration the selected transforms
  need but cannot use is skipped: a dialog lists each one with the reason
  and asks for confirmation before the export starts.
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
  - **Parallax correction**: maps through the plane at
    `default_parallax_depth_m` (10 m) instead of the plane at infinity, with
    each dataset's own calibration and square size. It does not use the
    fine-tuning offset of the GUI.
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
  pixel has not been verified. The *Max Overlap* view of the viewer shows
  the same crop, so its boxes are where the export puts them.
- **Labels**: only labels (`manual` and `reviewed`) are exported, never
  suggestions. Each label keeps its provenance (see
  [Label Provenance](#label-provenance)). Each exported image gets the **union** of both
  channels' labels. Its own labels follow the same undistortion and crop
  as the image. The labels of the other channel are projected into its frame
  ([Homography of a plane](#homography-of-a-plane)) and then follow the same
  crop, when a calibration relates the two channels; when the other
  channel's image is missing or cannot be read, the calibration gives its
  size. A label that cannot be projected counts as a label error. The output uses the project's YAML format,
  with one file per image at `labels/{lwir,visible}/{base}.yaml`.
- **Images without labels**: they are exported too, with no label file. A
  training set uses them as background images (images with no objects), as
  is usual for YOLO. The export has no option to leave them out.

### Single-channel export

When only one channel is checked, the images are not aligned with each other,
and only undistortion (with its crop) is applied if requested; the labels
follow it. Labels from the other channel are projected into the exported channel's frame when a
calibration relates the two channels. Without one, they are left out.

### Images marked for deletion

Pairs tagged in `.image_labels.yaml` are left out of the export. To remove them
from disk too, delete them with the usual workflow before exporting.

### Provenance: `.export_info.yaml`

The export writes this file at its root. It contains:

- Metadata: who exported it, when, with which app version, and from which tool (`generated`), and the source workspace path.
- The parameters: channels, transforms (on or off), resolution mode, and
  label sources.
- Totals and per-dataset stats: image counts, label counts, skip reasons, and
  errors. `image_errors` counts the images of an exported channel that were
  not written: unreadable, failed to write, or, in an aligned pair, missing
  the other image or without overlap. `label_errors` counts the label files
  that could not be read or written and the labels that could not be
  projected. The dialog's summary gives both counts, and it shows ⚠ instead
  of ✓ when either is above zero.
- For each dataset, a `calibration` record of the calibration applied: its
  source (own, collection, or workspace default), the source folder, and the
  name, solve time, and SHA-256 hash of each file. When a dataset was
  exported without its calibration (it is broken, or nothing in the export
  uses it), `calibration_not_applied` says why.
- For each dataset, `parallax_depth_m`: the depth of the plane its channels
  were mapped through, or none when the channels were not mapped or the
  parallax correction was off or could not be applied.
- For each dataset, a `label_schema` record of the labels YAML its labels follow
  (the `labels_config.yaml` that applies to the dataset, else the repository
  default; a labels YAML chosen in the GUI is not taken into account): file name,
  `schema_version`, and SHA-256 hash, the same record a labelling run keeps.
  When that YAML cannot be read or is malformed, the dataset is not exported
  (its labels cannot be exported against it), and its `error` gives the file
  and the problem; the other datasets are exported.
- A `calibrations` map with the content of each calibration applied, once,
  keyed by the hashes of its files: intrinsics and distortion per channel,
  extrinsic R and T, square size, and
  the 3×3 export homography when there is one. Versions before 0.12.0 wrote a single snapshot of the first dataset
  processed instead.
- `cancelled: true` if the export was cancelled.

External tools can read the calibration and the parameters from this file
without re-running the calibration pipeline. It is written last, once every
image and label file is written; an export that cannot write it fails. Before
writing anything, an export writes a hidden `.export_in_progress.yaml` that
lists its datasets, and it deletes that file once `.export_info.yaml` is
written. A folder that holds it is an interrupted export, which the next
export to that folder offers to replace.

## Data Persistence

All data persists on disk. Each dataset keeps its own files, and the workspace
and the app keep a few more.

In each dataset folder:

- **`.image_labels.yaml`**: delete tags, calibration marks, overrides, archived entries, sweep flags, and the dataset note. Each tag and calibration candidate records when, by whom, with which app version, and how it was set (`provenance`: `manual`, or the sweep or tool that set it, such as `sweep:duplicates` or `cli`), and the record of a pair moved to the trash keeps its tag and when it was deleted. A file that cannot be read, or that has a section of the wrong type, is never overwritten: the dataset opens without saving, with a warning that names the file, and the window title says so until the file is fixed or removed and the dataset is opened again.
- **`.summary_cache.yaml`**: stats summary for fast loading of the workspace table.
- **`calibration/*.yaml`**: detected corners and image sizes, one file per image, with the provenance of the detection that found them (`sweep:chessboard` in the GUI, `cli` from the command line). When a pair goes to the trash, its corners are kept in `.image_labels.yaml` and its corner file is deleted; restoring the pair writes the file back. A corner file is written or deleted together with the save of `.image_labels.yaml` that records the change (for example, unmarking a candidate deletes its file at that save), so the two always agree.
- **`calibration_intrinsic.yaml`** / **`calibration_extrinsic.yaml`**: clean calibration matrices (exportable), with the provenance of the solve. The extrinsic file also names the intrinsic file it was solved with (`intrinsic_ref`, see [CALIBRATION.md](CALIBRATION.md#solving-with-an-inherited-calibration)).
- **`.calibration_errors_cached.yaml`**: per-view reprojection errors (hidden cache).
- **`.labels_summary_cache.yaml`**: label summary statistics for fast report loading.
- **`.stereo_alignment.yaml`**: write-only export of the active LWIR→Visible homography (the plane at the reference depth plus the fine-tuning offset, or the plane at infinity with the parallax correction off), the parameters that produced it, and the calibration applied. It is refreshed whenever the parallax changes or a dataset with calibration loads, and the GUI never reads it back. External tools can use it to apply the same alignment without re-running the calibration pipeline. At a collection root it is written only when every dataset of the collection uses the same calibration, since it speaks for all of them; otherwise an existing one is deleted. A calibration imported for the session neither writes nor deletes it.
- **`labels/{channel}/{base}.yaml`**: labels in YAML, one file per image and channel. Only manual and accepted labels are saved. The file starts with a header (app version, `schema_version`, and the time of the last write), and each label has its `provenance` (see [Label Provenance](#label-provenance)), an `id` that is never reused in that file (`next_id` keeps the next one, also after the newest label is deleted), its `attributes`, the attributes filled automatically and not yet confirmed (`suggested_attrs`), and the values of adjacent frames that contradict a person's (`attr_conflicts`). A file that cannot be read is reported and never overwritten.
- **`labels/suggestions/{base}.yaml`**: the detector suggestions of one image and their review status, both channels in one file (see [Suggestions and Review](#suggestions-and-review)). A file that cannot be read is reported and never overwritten.
- **`labels/autolabel_runs.yaml`**: the record of each detection run that a label or suggestion cites.
- **`.dataset.lock`**: marks the dataset as in use by one program (see [Concurrent Use](#concurrent-use-dataset-in-use-and-changed-on-disk)). It stays in the folder, empty, when the dataset is free.
- **`.image_labels.yaml.conflict-<time>`**: hidden copy of the changes the viewer could not save because another program changed `.image_labels.yaml` first (see [Concurrent Use](#concurrent-use-dataset-in-use-and-changed-on-disk)), with the corner files not written into the dataset in `.image_labels.yaml.conflict-<time>.corners`. The app never reads them back.

At the workspace root:

- **`.workspace_config.yaml`**: workspace settings (default calibration paths and chessboard square size). The default calibration paths are stored relative to the workspace root. A default whose files are missing (for example, absolute paths written on another machine) or in two different folders is broken: set it again from the dataset that holds the calibration files.
- **`labels_config.yaml`**: copy of the labels YAML chosen with "Configure labels YAML…".

For the app as a whole:

- **`~/.config/multispectral_viewer/cache.yaml`**: app preferences, such as the view options, the stereo alignment mode, and the parallax correction, plus the recently opened datasets. It is saved when a preference changes or a dataset opens, never by the dataset cache writes. A file written by an older version is slimmed on its first load: the per-dataset state it kept (now only in each dataset's own cache files) and the unused `dataset_kinds`, `recent_collections`, `last_collection`, `parallax_h` and `parallax_v` entries are dropped.

Data ownership follows the hierarchy. Datasets produce and store the data, collections aggregate it, and the workspace coordinates. Collections and the workspace store little of their own and mostly read the aggregated data from below.

Each dataset updates its own cache files. To limit write operations, a timer writes the pending changes once the dataset has gone about two seconds without changes. Opening and browsing a dataset or collection writes nothing unless loading changed its state, and a save keeps the fields that a newer version wrote. Every file is written to a hidden `.<name>.<…>.tmp` file in the same folder and then renamed onto the target, so readers never see a half-written file, and a crash or a full disk leaves the previous version.

### Changes that cannot be saved

A save that fails (a full disk, or no permission to write), also when only a corner file could not be written, keeps its changes pending: the status bar says "Not saved: …", and the next save tries again. "Saved" messages appear only once the files are written.

Before the viewer closes the open dataset or collection (to open another one, change workspace, run a workspace operation, read it again after a conflict, or exit), it saves it and, if that fails, tries once more. When changes are still not saved, a dialog names the datasets and offers:

- **"Retry"**: save again.
- **"Save a copy in another folder…"**: writes the pending changes to the chosen folder as `<dataset folder name>.image_labels.yaml.recovery-<time>`, with the corner files not written into the dataset in a `.corners` file next to it. Copying it over the dataset's `.image_labels.yaml` (and each corner entry to `calibration/<base>.yaml`) restores the changes; the app never reads it.
- **"Discard changes and continue"**: after a confirmation, closes the dataset without its changes.
- **"Cancel"**: keeps the dataset open, and the action that asked does not start. When exiting, the app asks again after stopping the background work, without "Cancel".

An operation started after a dataset was closed without its changes (a workspace operation, or a delete or restore in a collection) skips that dataset and names it, since its tags on disk are not the ones the user left. After a copy that worked for some datasets only, the dialog asks again about the others alone.

While the open dataset or collection cannot save its `.image_labels.yaml` (its last save failed, another program changed it, or it could not be read), delete, restore, untag, and reset are refused with "Changes cannot be saved": the record of the pairs they move lives in that file. In a collection, one such dataset is enough.

## Concurrent Use: Dataset in Use and Changed on Disk

A dataset is changed by one program at a time: the viewer, or a command-line tool. A program that writes a dataset takes a lock on its `.dataset.lock` file and writes into it who holds it (the tool, the process, the computer, the user, and since when). The lock is released when the program closes the dataset or exits, also after a crash. A collection locks each of its datasets. Folders with no `lwir/`, `visible/`, or trash are not locked.

The viewer holds the lock of the open dataset or collection, so the command-line tools skip it (see [Command-Line Tools](#command-line-tools)). When the viewer opens a dataset (also at startup, or from the recent list) that another program holds, a **"Dataset in use"** dialog names the holder and offers:

- **"Open when it is free"**: the viewer polls every few seconds and opens the dataset as soon as the other program releases it. The status bar says it is waiting. The wait holds while the viewer is busy with the open dataset (a dialog, a detection or labelling run, a delete by reason, a save, a workspace operation, or a sweep, search, or solve the user started), so that action is not pulled from under it.
- **"Cancel"**: keep working on what is open now.

A lock that names another computer usually comes from a copy (a backup or a synced disk), since a lock only works within one computer. The dialog then offers **"Take over…"** instead, which asks for confirmation: take over only if no program on the other computer is changing this copy.

A dataset whose folder cannot be locked (read-only, no permission to write, or a disk without file locks) cannot be opened, and a message says why. There is no read-only mode: copy the dataset to a writable local folder. Workspace operations skip the datasets that another program holds or that cannot be locked, and list them in their summary.

**Changed on disk.** If another program changes a dataset's `.image_labels.yaml` (tags, calibration marks, and the note) after the viewer read it, the viewer does not overwrite it. It keeps the other program's version and saves its own changes to a hidden copy next to it, `.image_labels.yaml.conflict-<time>` (with a `-<n>` suffix when that name exists). A **"Dataset changed on disk"** dialog explains what happened and offers:

- **"Reload now"**: show the other program's version. The changes made in the viewer stay only in the hidden copy.
- **"Later"**: keep working on the current view.

Until the dataset is read again, its changes are not saved in the dataset folder: each save rewrites the same hidden copy, and the window and tab titles show " · not saving: changed on disk". Closing the app in that state warns which copy holds the latest changes, and delete, restore, untag, and reset are refused (see [Changes that cannot be saved](#changes-that-cannot-be-saved)). The corner files are not written into the dataset either: they go with the hidden copy. Label files are checked in the same way: a label file changed by another program is read again before the next change. One case is not caught: when a save from a fresh read in the viewer (a note typed in the workspace table, or a workspace operation) follows a change made by another program, an older view of the same dataset that has not saved yet can still overwrite that change.

## Command-Line Tools

Two tools in `scripts/` do the long jobs of the GUI without it, with the same code: `autolabel_cli.py` labels like "Run labelling on dataset…", and `detect_chessboards_cli.py` detects chessboards like "Auto search calibration candidates…". Run them with the project's Python environment (`.venv/bin/python`, see the [README](../README.md#-installation)); for an overnight run, start them under `nohup` or `tmux` so that closing the terminal does not stop them.

Both take one or more dataset, collection, or workspace folders, and process every dataset under them, at any depth. They share these options:

- `--only GLOB` (repeatable): only the datasets whose key or folder name matches.
- `--dry-run`: report what would be done, per dataset, and write nothing. A dry run exits with 0 (2 on a usage error, 130 on Ctrl+C); it lists the datasets it would skip.
- `-v` (debug messages) or `-q` (no progress bars), and `--log-file PATH`.

Without `--log-file`, the log goes to `logs/cli_<tool>_<time>.log` in the repository; *Help › Report a problem…* and `./scripts/make_report.sh` include the newest one.

### autolabel_cli.py

```sh
python scripts/autolabel_cli.py /data/workspace --channel visible --model gdino-base
python scripts/autolabel_cli.py /data/collection --channel lwir --model yolo-custom \
    --weights best.pt --scope outdated --gpu-share 0.5 --labeller alice --dry-run
```

It stores suggestions in `labels/suggestions/` of each dataset, for review in the viewer, and never writes a label file. Its options:

- `--channel visible|lwir` and `--model` (`gdino-base`, `gdino-tiny`, `yolo26l`, `yolo26s`, `yolo-custom` with `--weights PATH`, or `ensemble-gdino-yolo26`), both required (`--model` is not given with `--attributes-only`).
- By default the suggestions also get the attribute values the labels YAML suggests on the channel, from SigLIP 2, as with "Suggest attributes with SigLIP 2 (recommended)" in the GUI. `--no-attributes` suggests boxes only. `--attributes-only` detects nothing and fills the empty attributes of the labels already there, like "Suggest attributes for labels…"; `--model`, `--weights`, `--scope`, `--threshold` and `--forget-rejected` do not apply then.
- `--allow-cpu`: run the models on the CPU when CUDA cannot be used. Without it, the tool says why (no NVIDIA GPU, or one CUDA cannot use, with the reason) and exits with 2 before loading anything. A run logs the device check; a dry run does not check the GPU.
- `--config PATH`: the labels YAML. By default, the `labels_config.yaml` that applies to the first folder (the workspace copy), else the repository default.
- `--scope missing|outdated|all`: the images without suggestions (default), the ones with suggestions from another model or labels YAML, or every image, as in the GUI dialog.
- `--forget-rejected`: forget what was reviewed in earlier runs: propose again the boxes rejected and the boxes a person saved with another class.
- `--labeller NAME`: the author recorded on the run (default `user@host`).
- `--threshold F`: the confidence threshold, instead of the model's own.
- `--gpu-share F`: use at most this fraction of the GPU memory and pause briefly after each image, to share the GPU with another job (such as a training).

Each run is recorded with origin `cli` (see [Suggestions and Review](#suggestions-and-review)). An image that fails is reported and the run goes on. Exit code 2 also covers a run refused for lack of a usable GPU.

### detect_chessboards_cli.py

```sh
python scripts/detect_chessboards_cli.py /data/workspace
python scripts/detect_chessboards_cli.py /data/calibration_collection --only 'set*' --workers 4 --dry-run
```

Besides the shared options, it takes `--limit N` (only the first N images of each dataset) and `--workers N` (parallel workers; the default fits the machine as in the GUI). It detects the chessboard (pattern size from `config.py`) in the images that the GUI's auto search scans (not tagged for delete, with both channels, not a calibration candidate yet) and in the candidates without detection results, skipping the images that already have a corner file. Each detection goes to the image's corner file, `calibration/<base>.yaml`, with origin `cli`; it never writes `.image_labels.yaml`. The corner files become automatic calibration candidates, with their results, the next time the dataset, or a collection that holds it, is opened in the viewer (see [CALIBRATION.md](CALIBRATION.md#corner-files-and-calibration-candidates)). The workspace table refreshes after the run, but it counts these candidates only once the dataset has been opened. A dataset whose `.image_labels.yaml` cannot be read is skipped and listed at the end, and a corner file that cannot be written counts as a failure; a dry run reports both.

### Datasets in use, interruption, and exit codes

A tool locks each dataset while it works on it (see [Concurrent Use](#concurrent-use-dataset-in-use-and-changed-on-disk)), so there is no need to close the dataset in the viewer first: a dataset that the viewer or another tool holds, or that cannot be locked (read-only), is skipped and the run goes on. The tool warns about it at the start and lists the skipped datasets at the end, each with its holder, for example:

```text
1 dataset(s) skipped, they could not be locked:
  /data/col/set_a: in use by viewer (gui) pid 4242, alice@lab-pc, since 2026-12-02T10:15:03+01:00
Close them in the viewer or wait for the other tool to finish.
Then re-run with --only set_a
```

A lock that names another computer ("locked on another host") was most likely copied with the dataset. Check that no program on that computer still uses this copy, then delete `<dataset>/.dataset.lock`, or open the dataset in the viewer and use "Take over…".

The first Ctrl+C stops cleanly and keeps what is done: the labelling ends after the current image, and the chessboard detection drops the images not started yet and waits for the running ones. A second Ctrl+C aborts (the chessboard detection still lets the running detections end). The exit code says how the run ended:

| Code | Meaning |
|---|---|
| 0 | Done. |
| 1 | Some image failed, a file could not be written, or an unexpected error (see the log). |
| 2 | Usage error, or no dataset matches. |
| 3 | Some datasets were skipped: in use, could not be locked, or (chessboard detection) with an unreadable `.image_labels.yaml`. |
| 130 | Interrupted with Ctrl+C. |

When several apply, the first of 130, 1 and 3 is returned, so a run with a failed image and a skipped dataset exits 1. The skipped datasets are listed at the end of the output, unless the run is aborted with a second Ctrl+C or stops on an unexpected error; after a first Ctrl+C, the chessboard detection lists only those among the datasets it reached.

While a tool holds a dataset, the viewer does not open it, nor a collection that contains it: the "Dataset in use" dialog offers to open it when it is free. Workspace operations skip it and list it in their summary. The workspace table, the notes, and the label reports still read it, and the table refreshes when the tool writes.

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
- Workspace sweeps process several datasets in parallel, with the same number of workers as the workspace scan.
- Calibration detection runs in its own pool of `max(2, min(8, cpu_count - 2))` threads.
- The workspace scan uses `max(2, min(6, (cpu_count - 1) // 2))` threads, so it never gets more workers than calibration detection.
- Cache writes are serialized by a lock, so they run one at a time.
