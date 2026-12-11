<p align="center">
  <img src="../src/frontend/resources/media/banner.png" alt="Multispectral Dataset Viewer" width="70%"/>
</p>

# Getting started

This guide walks through the main tasks of the Multispectral Dataset Viewer, from opening a workspace to exporting a clean dataset. Each section lists the steps and shows where to click. In the screenshots, a red outline marks the menu entry or button to use, and numbered red discs mark the areas described below the image.

For every option of each menu, panel and shortcut, see [GUI_FUNCTIONALITIES.md](GUI_FUNCTIONALITIES.md). For how the calibration works internally, see [CALIBRATION.md](CALIBRATION.md).

## Before you start

- Install the app as described in the [README](../README.md#-installation) and launch it from the repository root with `./scripts/run_debug.sh`.
- Organize the data as a workspace: a folder with one subfolder per dataset, each with `lwir/` and `visible/` subfolders, optionally grouped into collections. The [README](../README.md#-dataset-expected-structure) shows the expected structure.

## 1. Open a workspace

1. The first time you launch the app, it shows a start screen. Click **Open workspace…** and select the workspace folder. The app reopens the same workspace at the next launch, and *Workspace › Open workspace…* switches to another one at any time.

   <p align="center">
     <img src="media/getting_started/01_start_screen.png" alt="Start screen with the Open workspace… button outlined" width="100%">
   </p>

2. The **Workspace view** tab lists every dataset with its number of image pairs, delete candidates, labels and calibration images. The app scans the workspace in the background, so the counts fill in after a few seconds on large workspaces.

## 2. Open a dataset and browse it

1. Select the dataset in the table and click **Open selected**. The app loads it and switches to the **Dataset / Collection view** tab. Datasets you opened before are also listed in *Dataset › Load recent*.

   <p align="center">
     <img src="media/getting_started/02_workspace_tab.png" alt="Workspace view tab with its areas numbered" width="100%">
   </p>

   <img src="media/getting_started/markers/1.svg" height="20" alt="1"> Tabs: **Workspace view** (this table) and **Dataset / Collection view** (the images of the open dataset).<br>
   <img src="media/getting_started/markers/2.svg" height="20" alt="2"> Path of the open workspace.<br>
   <img src="media/getting_started/markers/3.svg" height="20" alt="3"> **Open selected** loads the selected dataset or collection.<br>
   <img src="media/getting_started/markers/4.svg" height="20" alt="4"> One row per collection and dataset, with its number of pairs, deleted pairs and their reasons, delete candidates, labels, calibration images, and the sweeps already run. The first row adds up the whole workspace.<br>
   <img src="media/getting_started/markers/5.svg" height="20" alt="5"> Free-text notes of the selected dataset, saved automatically.

2. The dataset tab shows one image pair at a time.

   <p align="center">
     <img src="media/getting_started/03_viewer.png" alt="Dataset / Collection view tab with its areas numbered" width="100%">
   </p>

   <img src="media/getting_started/markers/1.svg" height="20" alt="1"> Navigation: five pairs back, previous pair, go to a given image, next pair, and five pairs forward.<br>
   <img src="media/getting_started/markers/2.svg" height="20" alt="2"> **Delete selected** moves the pairs tagged for deletion to the `to_delete` folder of the dataset, after a confirmation. The number in brackets is how many there are.<br>
   <img src="media/getting_started/markers/3.svg" height="20" alt="3"> LWIR image, with the grid and, when present, the tags and the detected chessboard corners drawn over it.<br>
   <img src="media/getting_started/markers/4.svg" height="20" alt="4"> Visible image, with the same overlays.<br>
   <img src="media/getting_started/markers/5.svg" height="20" alt="5"> Metadata saved with each image.<br>
   <img src="media/getting_started/markers/6.svg" height="20" alt="6"> Statistics of the dataset: tags, calibration detections, and calibration errors.<br>
   <img src="media/getting_started/markers/7.svg" height="20" alt="7"> Status bar: messages on the left and the name of the current image on the right. While a task runs in the background, such as the duplicate sweep that starts the first time a dataset is opened, its progress bar appears just above, at the bottom right.

3. Move between image pairs with ← and → (or Space). Shift+← and Shift+→ jump five pairs, and Ctrl+G goes to a given image. The window title shows the position in the dataset.
4. Zoom with Ctrl+wheel and drag the image to pan.

## 3. Clean the dataset

Images that should not be used, such as duplicates, blurry frames, test patterns, or pairs with a missing channel, are first tagged as delete candidates. They leave the dataset only when you confirm it.

1. Run the sweeps from *Dataset › Detect delete candidates* (open dataset) or *Workspace › Detect delete candidates* (every dataset of the workspace). Pairs with a missing channel are tagged automatically when a dataset loads. The blur/motion sweep is still experimental, so review its suggestions.

   <p align="center">
     <img src="media/getting_started/04_delete_candidates_menu.png" alt="Dataset menu with the Detect delete candidates submenu open" width="100%">
   </p>

2. Review the images and tag any others by hand: right-click the image and choose a reason, or press D (duplicate), B (blurry), M (motion), S (sync mismatch) or P (pattern). The menu shows the equivalent Ctrl+Shift shortcuts. Del toggles the manual delete tag of the current pair.

   <p align="center">
     <img src="media/getting_started/05_image_context_menu.png" alt="Right-click menu of an image with the delete reasons outlined" width="100%">
   </p>

3. To check the result, *View › Filter* shows only the delete candidates, or only one reason.
4. *Dataset › Delete marked* moves the tagged pairs to the `to_delete` folder of the dataset, and *Dataset › Restore from trash* brings them back, either all of them or only those deleted for one reason.

## 4. Calibrate the cameras

Calibration needs a dataset with images of a chessboard seen by both cameras. The app expects a board of 7 × 7 inner corners (8 × 8 squares), set in `src/config.py`.

1. Open that dataset and choose *Calibration › Auto search calibration candidates…*. After you confirm the dialog, the app looks for the board in every image and tags the pairs where it finds it as calibration candidates. The progress bar at the bottom of the window shows the search.

   <p align="center">
     <img src="media/getting_started/06_calibration_menu.png" alt="Calibration menu with Auto search calibration candidates… outlined" width="100%">
   </p>

   <p align="center">
     <img src="media/getting_started/07_auto_search_dialog.png" alt="Auto calibration search dialog" width="45%">
   </p>

2. Browse the candidates to check the detections. The detected corners are drawn over both images.

   <p align="center">
     <img src="media/getting_started/08_detected_corners.png" alt="Image pair with the detected chessboard corners" width="100%">
   </p>

3. To review only the calibration images, choose *View › Filter › Calibration candidates*. The other filters of that group show the pairs with the board detected in both cameras (*Calibration with both detections*), in only one (*Calibration with single detection*), or in none (*Calibration without detections*). *View › Filter › Show all images* goes back to the whole dataset.

4. Choose *Calibration › Compute calibration matrices* to calibrate each camera (intrinsic calibration). A dialog asks how many views to keep per camera: the app keeps the most useful ones, and **Use all** disables the limit.

   <p align="center">
     <img src="media/getting_started/09_compute_calibration_dialog.png" alt="Compute calibration dialog" width="55%">
   </p>

5. Choose *Calibration › Compute extrinsic transform* to compute the position of one camera relative to the other. The dialog works the same way, with pairs instead of views.
6. Review the result in *Calibration › Check calibration report*. From top to bottom, it shows the summary of each calibration (error, views used and rejected, matrices), the board coverage and distortion maps of each camera, and the variety of board poses. Views with a large error are rejected automatically, and *Calibration › Check calibration outliers* lists them and lets you include them again.

   <p align="center">
     <img src="media/getting_started/11_calibration_report.png" alt="Calibration report: summary of each calibration" width="32%">
     <img src="media/getting_started/11_calibration_report_coverage.png" alt="Calibration report: board coverage and distortion maps" width="32%">
     <img src="media/getting_started/11_calibration_report_poses.png" alt="Calibration report: variety of board poses" width="32%">
   </p>

   With few views or pairs (fewer than 6 views per camera, or 10 pairs), the calibration cannot leave out the bad ones. If too few are accurate enough to reject the rest, the error stays above the limit. In both cases the calibration is still saved, but the app warns when the solve finishes, and the report and the dataset statistics mark it **Unreliable** in red. Add or recapture calibration images and compute it again.

7. To use this calibration for the other datasets of the workspace, choose *Workspace › Default Calibration › Set from current dataset…*. Datasets without a calibration of their own use the default one.

## 5. View the images aligned

1. *View › Undistort images* removes the lens distortion of both cameras.
2. *View › Stereo Alignment* projects the LWIR image onto the visible one. **Full View** shows both images complete, **FOV Focus** centers the view on the LWIR field of view projected onto the visible image, and **Max Overlap** crops both images to the largest region they share.

   <p align="center">
     <img src="media/getting_started/12_stereo_alignment_menu.png" alt="View menu with the Stereo Alignment submenu open" width="100%">
   </p>

   <p align="center">
     <img src="media/getting_started/13_aligned_view.png" alt="Aligned LWIR and visible images in FOV Focus mode" width="100%">
   </p>

   *View › Show Grid › Detailed* draws the same fine grid over both images, which helps to check that the same edges fall on the same lines.

3. The alignment assumes that the scene is at a fixed distance (10 m by default), so objects much closer or farther may look shifted. Fine-tune the shift with Shift+A / Shift+D (horizontal) and Shift+W / Shift+S (vertical), one pixel per press. *View › Stereo Alignment › Reset Parallax* goes back to the computed value. The fine-tuning is kept while the calibration stays the same, and the shift is computed again when you open a dataset with a different calibration.

## 6. Label objects

The app starts with the label schema of `config/labels_multispectral_dataset.yaml` (classes and their attributes). To use another one, choose *Labelling › Configure labels YAML…*.

1. To label by hand, choose *Labelling › Manual labelling mode* (Ctrl+L) and drag a box over the object, in either image. When you release the mouse, the **New Label** dialog asks for the class and its attributes.

   <p align="center">
     <img src="media/getting_started/14_labelling_menu.png" alt="Labelling menu with Manual labelling mode outlined" width="100%">
   </p>

   <p align="center">
     <img src="media/getting_started/14_draw_box.gif" alt="A box dragged over a person in the LWIR image opens the New Label dialog" width="100%">
   </p>

2. To label automatically, choose a detector in *Labelling › Configure model…* (Grounding DINO, YOLO, or an ensemble of both), then *Run labelling on current* or *Run labelling on dataset…*. With "Suggest attributes with SigLIP 2" ticked (the default), the suggestions also get the attribute values the labels YAML marks as suggested, such as a person's role, when the model is sure of them; *Suggest attributes for labels…* does the same for the labels you already have. The detections are kept as suggestions, shown with a dash-dot border and a ⟳ mark, until you review them: in manual or auto labelling mode, right-click one to accept, edit or reject it. Rejections are remembered, so a later run does not propose the same box again. Only accepted and hand-drawn boxes become labels.

   <p align="center">
     <img src="media/getting_started/14_suggestion_menu.png" alt="Pending suggestions with the right-click menu to accept, edit or reject one" width="100%">
   </p>

3. *Labelling › Label report…* summarizes the labels by class, channel and attribute. Its Review table shows, for each class, the suggestions by status (pending, accepted, edited, rejected, saved with another class, or covered by a label), the boxes drawn by hand, and the acceptance rate.

   <p align="center">
     <img src="media/getting_started/14_label_report.png" alt="Label report: overview and Review table" width="32%">
     <img src="media/getting_started/14_label_report_distribution.png" alt="Label report: distribution of the labels by class, size and position" width="32%">
     <img src="media/getting_started/14_label_report_classes.png" alt="Label report: attributes of each class" width="32%">
   </p>

## 7. Export the dataset

*File › Export…* (Ctrl+E) writes a copy of the selected datasets with the chosen corrections (undistortion, field-of-view alignment, parallax) and their accepted labels. Delete candidates are left out. [GUI_FUNCTIONALITIES.md](GUI_FUNCTIONALITIES.md#dataset-export) describes each option.

<p align="center">
  <img src="media/getting_started/15_export_dialog.png" alt="Export Dataset dialog" width="75%">
</p>

## 8. If something goes wrong

*Help › Report a problem…* saves a ZIP file with the logs and system information in the `reports/` folder of the repository. Attach it to a [GitHub issue](https://github.com/enheragu/multispectral_check/issues) or send it by email.

After an unexpected error, the app saves that file on its own and shows where. If the app closed suddenly, the next start offers to create it. If the app does not start, run `./scripts/make_report.sh` in a terminal.

<p align="center">
  <img src="media/getting_started/16_help_menu.png" alt="Help menu with Report a problem… outlined" width="100%">
</p>

---

The screenshots are generated with `scripts/docs/capture_screenshots.py`, which opens the app on a sample workspace (small subsets of the Bremen and UMH datasets, with faces and license plates pixelated) and repeats these steps. Run it again after changing the interface.
