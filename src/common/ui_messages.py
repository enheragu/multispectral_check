"""Shared UI strings and formatting helpers."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence, Tuple

from config import (APP_NAME, LABELS_CONFIG_FILENAME, SUPPORT_EMAIL, WORKSPACE_SETTINGS_FILENAME,
                    get_config)

DELETE_BUTTON_TEXT = "Delete selected"
RESTORE_ACTION_TEXT = "Restore from trash"
STATUS_NO_IMAGES = "No images"
MSG_LOAD_DATASET_FIRST = "Load a dataset first."
MSG_WORKSPACE_WRITE_RUNNING = "Workspace operation in progress…"
MSG_ALL_PAIRS_TRASHED = "All pairs are in the trash (to_delete). Use Dataset › Restore from trash."
MSG_WORKSPACE_WRITE_DEFERRED = (
    "A workspace operation is changing this dataset. It opens when the operation ends."
)
# A pair "Delete by reason" is moving to the trash: busy until the job ends (DatasetActions.is_moving).
MSG_PAIR_BEING_MOVED = "Being moved to the trash (Delete by reason)…"
MSG_DATASET_CHANGED_WHILE_ASKING = "Another dataset was opened while asking. Nothing was changed."
MSG_RESET_IS_PER_DATASET = (
    "A collection is not reset as a whole: reset works on one dataset at a time. Open each of its "
    "datasets and reset it, or select it in the workspace table and use "
    "Workspace › Reset selected dataset (dangerous)…"
)
# Answers of the "Dataset in use" dialog (ImageViewer._handle_dataset_in_use).
BUTTON_OPEN_WHEN_FREE = "Open when it is free"
BUTTON_TAKE_OVER = "Take over…"
# A lock whose holder could not be read: the other program was still writing the lock file.
HOLDER_STARTING_UP = "another program (starting up)"
# A dataset whose saved state another program changed (ImageViewer._handle_disk_conflict).
BUTTON_RELOAD_NOW = "Reload now"
BUTTON_RELOAD_LATER = "Later"
TITLE_NOT_SAVING = "not saving: changed on disk"
TITLE_DATASET_CHANGED_ON_DISK = "Dataset changed on disk"
# A dataset whose .image_labels.yaml cannot be read: opened without it, and never saved.
TITLE_NOT_SAVING_UNREADABLE = "not saving: unreadable cache file"
TITLE_CACHE_UNREADABLE = "Dataset file cannot be read"
# Datasets whose save did not reach the disk (a write error): retried by the next save.
TITLE_NOT_SAVED = "Changes not saved"
# Untag all / untag by reason is a reset: no override is recorded (unlike untagging one image),
# and the ones recorded before stay (ViewerState.remove_marks).
MSG_UNTAG_IS_RESET = ("Automatic sweeps may tag these images again, except those whose automatic tag "
                      "a person had already replaced or removed by hand.")
# The operations that delete, move, restore or reset data, one at a time (OperationGuard),
# named as the menus name them: the refusal of another one says which one runs.
OP_DATASET_DELETE = "Dataset › Delete marked"
OP_DATASET_RESTORE = "Dataset › Restore from trash"
OP_DATASET_UNTAG = "Dataset › Untag delete candidates"
OP_DATASET_RESET = "Dataset › Reset dataset"
OP_WORKSPACE_DELETE = "Workspace › Delete marked"
OP_WORKSPACE_RESTORE = "Workspace › Restore from trash"
OP_WORKSPACE_UNTAG = "Workspace › Untag delete candidates"
OP_WORKSPACE_SWEEP = "Workspace sweep"
OP_WORKSPACE_RESET = "Workspace › Reset workspace"
OP_WORKSPACE_RESET_SELECTED = "Workspace › Reset selected dataset"
OP_CLEAR_EMPTY = "Workspace › Clear empty dataset folders"
TITLE_OPERATION_RUNNING = "Operation in progress"
TITLE_CANNOT_SAVE_RECORD = "Changes cannot be saved"
# A dataset asked for while "Delete by reason" moves the open dataset's files (ImageViewer).
MSG_OPEN_AFTER_DELETE_JOB = (
    "Delete marked is moving files of the open dataset. The dataset you asked for opens when it ends."
)


def operation_running_message(running: str) -> str:
    """Refusal of a data operation while ``running`` (another one) runs (OperationGuard)."""
    return (f"Wait for “{running}” to end, then try again: only one operation that deletes, "
            "moves, restores or resets data runs at a time.")

def moving_refused_message(operation: str, datasets: Sequence[Tuple[str, str]]) -> str:
    """Refusal of an operation that moves, restores, untags or resets pairs while the open
    dataset it covers cannot save its cache file (OperationGuard). ``datasets``: (name, why),
    why one of DatasetSession's CANNOT_SAVE_* values."""
    cache = get_config().dataset_cache_filename
    why_text = {
        "unreadable": f"its {cache} could not be read when it was opened, and is kept as it is: fix "
                      "or remove it, then open the dataset again",
        "conflict": f"another program changed its {cache} after it was read here: open the dataset "
                    "again (the changes made here are kept in a hidden copy next to it)",
        "failed": f"its last save could not be written (the log says why): once the disk can be "
                  "written, save with File › Save current status",
    }
    listed = "\n".join(f"'{name}': {why_text.get(why, why)}." for name, why in datasets)
    return (f"\u201c{operation}\u201d is not run. What it moves, restores, untags or resets is "
            f"recorded in the saved marks of the open dataset, and they cannot be saved now:\n{listed}")


HELP_OVERVIEW = (
    f"{APP_NAME} shows LWIR and visible image pairs side by side. Use it to review datasets, "
    "tag images to delete or to use for calibration, calibrate the cameras, and label objects. "
    "Sweeps and detections run in the background.\n\n"
    "⚠ This help is a work in progress, so some entries may lag behind recent changes to the menus."
)
# Menus in menu bar order (the help dialog shows them in this order).
HELP_MENU_SECTIONS: Sequence[Tuple[str, Sequence[Tuple[str, str]]]] = [
    (
        "File",
        [
            (
                "Save current status",
                "Save the state of the open dataset now (Ctrl+S). "
                "Changes are also saved automatically after a short delay.",
            ),
            (
                "Open Workspace Config…",
                f"Open the workspace settings file, {{workspace}}/{WORKSPACE_SETTINGS_FILENAME}, in the system "
                "editor. The file is created with default values if it does not exist.",
            ),
            (
                "Export…",
                'Open the "Export Dataset" dialog (Ctrl+E). It exports the chosen datasets of the '
                "workspace, optionally undistorted and aligned, with their labels.",
            ),
            ("Exit", "Close the application (Ctrl+Q)."),
        ],
    ),
    (
        "Workspace",
        [
            ("Open workspace…", "Choose the folder that contains your datasets and collections."),
            ("Refresh workspace", "Scan the workspace folder again and update the dataset statistics."),
            (
                "Detect delete candidates",
                "Run a sweep on every dataset of the workspace. The submenu has one entry each for "
                "duplicates, blur and motion (⚠ experimental), patterns, and missing pairs, "
                "plus one that runs all sweeps.",
            ),
            (
                "Untag delete candidates",
                "Remove the delete marks of every dataset, all at once or by reason. No files are moved. "
                "Automatic sweeps may mark these images again.",
            ),
            (
                "Delete marked",
                "Move the marked pairs of every dataset into its to_delete folder, all at once or by reason.",
            ),
            (
                "Restore from trash",
                "Move the pairs in to_delete back into every dataset, all at once or by reason. "
                "By reason, only the pairs that were deleted with that reason come back. "
                "Like the other entries that change datasets, it saves the open dataset first "
                "and reads it again afterwards.",
            ),
            (
                "Clear empty dataset folders",
                "Choose a root folder. The app finds the dataset folders under it that have lwir/ or "
                "visible/ but no images, and asks for confirmation. It then deletes those folders "
                "permanently, with everything inside. A dataset with images in its trash "
                "(to_delete) is not considered empty.",
            ),
            (
                "Default Calibration",
                "Set the calibration for datasets that have none of their own and are in no collection "
                "with one. The submenu sets it from the open dataset, clears it, or shows its details. "
                "A broken default (its files missing) is shown as broken until it is set again or cleared.",
            ),
            ("Label report…", "Show label statistics for all datasets of the workspace."),
            (
                "Reset selected dataset (dangerous)…",
                "Reset the dataset selected in the workspace table, in the same way as the reset of "
                "the Dataset menu. It does not apply to collections.",
            ),
            (
                "Reset workspace (dangerous)…",
                "Reset every dataset of the workspace in the same way. Type RESET to confirm.",
            ),
        ],
    ),
    (
        "View",
        [
            ("Undistort images", "Show the images corrected for lens distortion with the calibration (toggle)."),
            ("Show Grid", "Draw a framing grid over the images. Choose Off, Thirds, or Detailed (9×9)."),
            (
                "Stereo Alignment",
                "Align the two images with the stereo calibration. Choose Disabled, Full View, "
                'FOV Focus, or Max Overlap. "Apply Parallax Correction" adds a manual offset on top '
                "of the calibration, and Shift+W/A/S/D moves it by 1 px. "
                '"Reset Parallax" sets the offset back to zero and, while alignment is on, '
                "recomputes it from the calibration.",
            ),
            (
                "Labels display",
                '"Show labels" draws the label boxes of each channel. "Show projected labels" also '
                "draws the boxes of the other channel, projected onto this one with dashed lines. "
                '"Show covered suggestions (debug)" also draws the suggestions that a label of the '
                "same class already covers.",
            ),
            (
                "Show image info overlay",
                "Show the delete and calibration markers, the detected chessboard corners, and the "
                "status text (toggle). The grid and the labels stay visible when it is off.",
            ),
            (
                "Filter",
                "Show only some images. The options are all images, calibration candidates "
                "(any, both, single, or no detections), and delete candidates (all, or one reason, "
                "pattern match included).",
            ),
            ("Toggle full screen", "Maximize or restore the window (F11). The title bar stays visible."),
        ],
    ),
    (
        "Dataset",
        [
            (
                "Load collection...",
                'Switch to the "Workspace view" tab and refresh it. To open a dataset there, '
                'select its row and click "Open selected".',
            ),
            ("Load recent", "Reopen a recently opened dataset or collection."),
            (
                "Detect delete candidates",
                "Run a sweep on the open dataset. The submenu has the duplicate sweep "
                "(signature-based), the blur/motion sweep (⚠ experimental), and the pattern sweep.",
            ),
            (
                "Untag delete candidates",
                "Remove delete marks, all at once or by reason. No files are moved. "
                "Automatic sweeps may mark these images again.",
            ),
            (
                "Delete marked",
                "Move marked pairs into the to_delete folder of the dataset, all at once or by reason.",
            ),
            (
                "Restore from trash",
                "Move pairs from to_delete back into the dataset, all at once or by reason. "
                "By reason, only the pairs that were deleted with that reason come back. "
                "With a collection open, it restores each of its datasets. A dataset with "
                "every pair in the trash still opens, so it can be restored.",
            ),
            (
                "Reset dataset (dangerous)…",
                "Restore the trashed images, clear all marks, and remove the computed calibration "
                "and the cached state. Labels and detected chessboard corners are kept, so images "
                "with corners stay calibration candidates. Type the dataset name to confirm.",
            ),
        ],
    ),
    (
        "Calibration",
        [
            (
                "Auto search calibration candidates…",
                "Look for chessboard patterns in every image not marked for deletion. "
                "Images with a pattern become calibration candidates.",
            ),
            ("Detect chessboards", "Detect the chessboard corners on every calibration candidate."),
            ("Compute calibration matrices", "Solve the intrinsic matrices of the LWIR and visible cameras."),
            (
                "Compute extrinsic transform",
                "Estimate the stereo transform from the pairs detected on both cameras. It needs the "
                "dataset's own intrinsics: with inherited ones, compute the calibration matrices first.",
            ),
            (
                "Check calibration outliers",
                'Open the "Calibration outliers" dialog. It lists the reprojection error of each '
                "calibration image, so you can include or exclude images and solve again.",
            ),
            (
                "Check calibration report",
                "Show the latest matrices, reprojection errors, and charts. A result solved with few "
                "views or pairs, or whose error stays above the outlier ceiling, is marked Unreliable "
                "in red. A calibration inherited from a "
                "collection or the workspace default is shown with a header that names its source. "
                "The report can be exported as PDF.",
            ),
            (
                "Export calibration debug overlays",
                "Export images with the detected corners and the reprojection drawn on them.",
            ),
            (
                "Import calibration data",
                "Apply a complete calibration from one YAML file, for this session only: every channel's "
                "intrinsics under 'channels' and the stereo transform under 'extrinsic'. "
                "An incomplete file is refused.",
            ),
        ],
    ),
    (
        "Labelling",
        [
            (
                "Configure model…",
                "Choose the detection model for automatic labeling from a list of six. The list has "
                "Grounding DINO (base or tiny), YOLO26 (large or small), a custom YOLO .pt file, "
                "and an ensemble of Grounding DINO and YOLO26. Only the custom model asks for a file. "
                "'Suggest attributes with SigLIP 2' (recommended, on by default) also suggests the "
                "attribute values that the labels YAML defines with 'suggest'. Without a usable GPU, "
                "the app says why and asks before running the models on the CPU.",
            ),
            (
                "Configure labels YAML…",
                "Choose the labels YAML file with the class schema. "
                f"It is copied to the workspace root as {LABELS_CONFIG_FILENAME}, "
                "after asking when that file already exists.",
            ),
            (
                "Reload labels config from source",
                "Copy the original labels YAML file into the workspace again and reload it.",
            ),
            (
                "Run labelling on current",
                "Run the detection model on the current image of the detection channel. Its "
                "suggestions replace the ones waiting for review; rejected ones stay rejected, and "
                "a box saved with another class is not proposed again.",
            ),
            (
                "Run labelling on dataset…",
                "Run the detection model on the images of the dataset, on the detection channel "
                "(with a collection open, on every dataset in it). A dialog asks which images: "
                "without suggestions, with suggestions from another model or labels YAML, or all. "
                "It runs in the background: the cancel button stops it, and each image is redrawn "
                "as it is done. scripts/autolabel_cli.py does the same from the terminal.",
            ),
            (
                "Suggest attributes for labels…",
                "Fill the empty attributes of the labels already there, on the detection channel, with "
                "SigLIP 2. Nothing is detected and no box changes. A value is filled only when the "
                "model is sure, and stays highlighted as suggested until you confirm it. It runs in "
                "the background like Run labelling on dataset…",
            ),
            (
                "Clear labels for current",
                "Delete the labels of the current pair in both channels; the change is saved immediately. "
                "Labels are stored as YAML files in labels/visible/ and labels/lwir/ of the dataset.",
            ),
            (
                "Clear suggestions…",
                "Remove the detector's suggestions of the current image or of every image, in both "
                "channels. Labels are not touched. What you reviewed is kept, so later runs do not "
                "propose it again: the rejected suggestions and the ones saved with another class, "
                "unless you choose to forget them. The cleared images "
                "count as without suggestions, so later runs and auto mode detect them again.",
            ),
            (
                "Manual labelling mode",
                "Draw boxes by hand (Ctrl+L). Press, drag, and release to draw a box, then pick its "
                'class in the "New Label" dialog. Right-click a box to accept, edit, reject, or delete it. '
                "Esc cancels a box being drawn.",
            ),
            (
                "Auto labelling mode",
                "Run the detection model on each image you open that has no suggestions yet, once "
                "per image while the mode is on (Ctrl+Shift+L). Right-click a box to accept, edit, "
                "reject, or delete it.",
            ),
            (
                "Detection channel: VISIBLE / LWIR",
                "Switch the channel that the detection model runs on between visible and LWIR.",
            ),
            (
                "Inter-frame label attribute propagation",
                "Fill in empty label attributes from the previous and next frames, matching boxes "
                "by overlap and optical flow (toggle, on by default). It needs sequential images. "
                "A value set by a person is never changed: a contradiction is marked ⚠ instead.",
            ),
            (
                "Labeller name…",
                "Set the name recorded as the author of everything this app writes in your name: "
                "labels, reviews, labelling runs, tags, delete records, calibration candidates, "
                "corner files, solves, and exports. Left empty, user@host is recorded.",
            ),
            (
                "Label report…",
                "Show label statistics for the open dataset or collection, such as counts per class, "
                "channel, and source, attribute distributions, and the review of the suggestions "
                "per class with the acceptance rate.",
            ),
        ],
    ),
    (
        "Help",
        [
            ("See help", "Open this dialog (Ctrl+H)."),
            ("About…", "Show the version, the repository link, and the contact address."),
            (
                "Report a problem…",
                "Create a diagnostic ZIP file under reports/ and offer to open its folder. "
                f"Email that file to {SUPPORT_EMAIL}.",
            ),
        ],
    ),
]

# Workspace Panel - the panel in the Workspace tab
HELP_WORKSPACE_PANEL: Sequence[Tuple[str, str]] = [
    (
        "Start screen",
        "Shown until a workspace is chosen (first launch). Its Open workspace… button does the same "
        "as Workspace › Open workspace…, and the app reopens that workspace at the next launch.",
    ),
    (
        "Dataset table",
        "Lists every dataset and collection with its statistics, and the first row adds up the "
        "whole workspace. The columns are Pairs, Deleted, Delete Reasons, Tagged to delete, Labels, "
        "Calibration, and Sweeps. Ctrl+C copies the selected row.",
    ),
    ("Open selected", 'Load the selected dataset or collection and switch to the "Dataset / Collection view" tab.'),
    ("Dataset Notes", "Free-text notes for the selected dataset. They are saved automatically."),
]

# Dataset/Collection View - the main image viewer panel
HELP_DATASET_VIEW: Sequence[Tuple[str, str]] = [
    ("Image pair display", "Shows the LWIR image on the left and the visible image on the right."),
    (
        "Navigation",
        "Use ← / → or Space, or the Previous, Next, ×5, and Go to… buttons. The window title shows "
        "the position as (i/total), and also the position within the active filter.",
    ),
    (
        "Status overlays",
        "A delete mark draws a colored border and an X cross over the image. A calibration "
        "candidate gets a colored border. Text in the top-right corner names the mark, the "
        "calibration status, and the reprojection errors. View › Show image info overlay hides them.",
    ),
    (
        "Labels overlay",
        "Draws the label boxes when labels exist (View › Labels display). Solid boxes are manual or "
        "accepted labels, dash-dot boxes are suggestions waiting for review, and dashed boxes are "
        "projected from the other channel.",
    ),
    (
        "Zoom and pan",
        "Ctrl+wheel zooms and a plain wheel scrolls. Drag with the left button to pan (in manual "
        "labeling mode, a drag draws a box instead). Both views keep the same zoom and position.",
    ),
    (
        DELETE_BUTTON_TEXT,
        "Button that moves every pair marked for deletion into the to_delete folder, after a confirmation.",
    ),
]

# Context menus (right-click) - separate from menubar
HELP_CONTEXT_MENUS: Sequence[Tuple[str, Sequence[Tuple[str, str]]]] = [
    (
        "Image view (right-click on an image)",
        [
            ("Previous image / Next image", "Move to the previous or next image (← / →)."),
            (
                "Delete marks",
                "Toggle one delete reason. The entries are Manual delete, Duplicate, Blurry, "
                "Motion blur, Sync mismatch, Missing pair, and Pattern match. "
                "The current mark appears checked.",
            ),
            ("Mark as calibration candidate", "Toggle the calibration candidate flag (C or Ctrl+Shift+C)."),
            (
                "Re-run calibration detection",
                "Detect the chessboard corners of this image again (Ctrl+Shift+R). "
                "Only shown for calibration candidates.",
            ),
            ("Enter manual labelling mode", "Switch to manual labeling (Ctrl+L)."),
            ("Enter auto labelling mode", "Switch to automatic labeling (Ctrl+Shift+L)."),
            ("Copy image path", "Copy the LWIR or visible image path to the clipboard."),
        ],
    ),
    (
        "Labeling modes (right-click on an image)",
        [
            (
                "Accept label",
                "Turn the suggestion under the cursor into a label. Editing a suggestion also accepts it.",
            ),
            ("Accept all labels on this image", "Accept every suggestion waiting for review on the current image."),
            ("Edit label", "Change the class, box, or attributes of the label or suggestion under the cursor."),
            (
                "Reject label",
                "Reject the suggestion under the cursor. Later runs do not propose it again.",
            ),
            ("Delete label", "Remove the label under the cursor."),
            (
                "Switch / Exit labelling mode",
                "Switch between manual and auto labeling, or leave the labeling mode.",
            ),
        ],
    ),
]

HELP_SHORTCUTS: Sequence[Tuple[str, str]] = [
    ("← / →", "Previous / next image"),
    ("Space", "Next image"),
    ("Shift+← / Shift+→", "Jump five images back / forward"),
    ("Ctrl+G", "Go to an image number"),
    ("F11", "Toggle full screen (maximize or restore the window)"),
    ("Ctrl+S", "Save the current status"),
    ("Ctrl+E", "Open the export dialog"),
    ("Ctrl+Q", "Exit the application"),
    ("Ctrl+H", "Open this help"),
    ("Ctrl+L", "Toggle manual labeling mode"),
    ("Ctrl+Shift+L", "Toggle auto labeling mode"),
    ("Esc", "Cancel the box being drawn"),
    ("Delete", "Toggle the manual delete mark"),
    ("D / B / M / S / P", "Toggle the duplicate, blurry, motion blur, sync mismatch, or pattern match mark"),
    ("Ctrl+Shift+D / B / M / S / P", "Same as D / B / M / S / P"),
    ("C or Ctrl+Shift+C", "Toggle the calibration candidate mark"),
    ("Ctrl+Shift+R", "Re-run calibration detection on the current image (calibration candidates only)"),
    ("Shift+W / A / S / D", "Move the parallax offset by 1 px (stereo alignment must be on)"),
]


def _pairs(count: int) -> str:
    return f"{count} pair" if count == 1 else f"{count} pairs"


def format_move_confirmation(count: int) -> str:
    return f"{_pairs(count)} will be moved into to_delete. Continue?"


def format_move_failure(failed: Iterable[str]) -> str:
    return "Could not move: " + ", ".join(failed)


def format_move_success(count: int, destination: str) -> str:
    return f"Moved {_pairs(count)} into {destination}"


def reset_warning_message(*, every_dataset: bool = False) -> str:
    """Describe what a dataset reset does (DatasetSession.reset_dataset_pristine)."""
    scope = "reset every dataset: restore" if every_dataset else "restore"
    return (
        f"This will {scope} trashed images, clear all marks, remove the computed calibration, "
        "and wipe cached state. Labels, the dataset note and detected chessboard corners are "
        "kept, so images with corners stay calibration candidates."
    )


def reset_left_in_trash_message(pairs: int, datasets: Optional[Mapping[str, int]] = None) -> str:
    """A reset that could not bring every trashed pair back (DatasetSession.reset_dataset_pristine):
    of one dataset, or of several with ``datasets`` (display name -> pairs left)."""
    to_delete = get_config().to_delete_dir
    if datasets:
        where = ", ".join(f"{name} ({count})" for name, count in sorted(datasets.items()))
        lead = (f"{_pairs(pairs)} could not be restored and stay in the {to_delete} folder of their "
                f"dataset: {where} (the log says why).")
    else:
        lead = f"Dataset reset, but {_pairs(pairs)} could not be restored and stay in {to_delete} (the log says why)."
    return f"{lead} Their tags and corners are kept, so a later restore brings them back."


def restore_prompt_message() -> str:
    return MSG_LOAD_DATASET_FIRST


def no_restore_items_message(reason_label: str = "") -> str:
    if reason_label:
        return f"No image pairs deleted as '{reason_label}' in to_delete."
    return "No image pairs available in to_delete."


def restored_pairs_message(count: int, reason_label: str = "") -> str:
    if reason_label:
        pairs = "pair" if count == 1 else "pairs"
        return f"Restored {count} '{reason_label}' {pairs} from to_delete."
    return f"Restored {_pairs(count)} from to_delete."


def calibration_removed_message(base: str) -> str:
    return f"Calibration tag removed from {base}"


# Calibration report header (CalibrationCheckDialog), by where the calibration comes from.
MSG_CALIBRATION_REPORT_OWN = "Latest computed calibration matrices and reprojection errors."
MSG_EXTRINSIC_STALE = (
    "The stereo calibration was solved with other intrinsic matrices than the ones shown here: "
    "compute the extrinsic transform again."
)


def calibration_source_name(source_dataset: Optional[str], source_dir: Optional[Path] = None) -> Optional[str]:
    """How the texts name the dataset, collection or file a calibration comes from.

    ``source_dataset`` is relative to the workspace (posix) when it lies inside it, else absolute:
    an absolute path shows as its last part (the full path goes in tooltips and problems). The
    workspace root itself ('.') shows as its folder name (``source_dir``). None when there is no
    name to show (e.g. a workspace settings file that cannot be read).
    """
    if source_dataset and source_dataset != ".":
        path = Path(source_dataset)
        return path.name if path.is_absolute() else source_dataset
    if source_dir is not None and Path(source_dir).name:
        return Path(source_dir).name
    return None


def calibration_source_text(source: str, source_dataset: Optional[str], problem: Optional[str] = None, *,
                            source_dir: Optional[Path] = None, broken: bool = False) -> str:
    """Where a calibration comes from (a CalibrationSource value), and whether it cannot be used:
    ``problem`` says why; ``broken`` alone only says that it cannot (for short texts whose
    tooltip holds the problem). No source with a problem means the calibration could not be
    determined (the resolver failed), not that there is none.

    The one wording of the calibration source: the status line, the export dialog, the
    set-default dialog, the calibration report and the extrinsic solver all use it.
    """
    name = calibration_source_name(source_dataset, source_dir)
    text = {
        "own": "own calibration",
        "collection": f"inherited from {name} (collection)" if name else "inherited from a collection",
        "workspace_default": (f"inherited from {name} (workspace default)" if name
                              else "inherited from the workspace default"),
        "imported": f"imported for this session from {name}" if name else "imported for this session",
        "none": "no calibration",
    }[source]
    if source == "none" and (problem or broken):
        text = "calibration could not be determined"
    if problem:
        return f"{text}, cannot be used: {problem}"
    return f"{text}, cannot be used" if broken else text


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:]


def calibration_inherited_header(source: str, source_dataset: Optional[str], intrinsic_solved: str,
                                 stereo_solved: str, source_dir: Optional[Path] = None) -> str:
    """Report header for an inherited calibration (``source``: a CalibrationSource value; the raw
    ``source_dataset``/``source_dir`` of the resolution, named here once)."""
    name = calibration_source_name(source_dataset, source_dir)
    charts = f"{name}'s chessboard images" if name else "the chessboard images it was solved from"
    return (
        f"{_sentence(calibration_source_text(source, source_dataset, source_dir=source_dir))}; "
        f"no calibration of its own; intrinsic solved {intrinsic_solved}, stereo solved {stereo_solved}; "
        f"charts from {charts}"
    )


def intrinsic_solve_inherited_warning(source: str, source_dataset: Optional[str], problem: Optional[str] = None, *,
                                      source_dir: Optional[Path] = None, broken: bool = False) -> str:
    """Compute-calibration confirmation for a dataset that inherits its calibration (``source``: a
    CalibrationSource value): solving gives it its own, and a broken inherited one is not in use."""
    where = calibration_source_text(source, source_dataset, source_dir=source_dir)
    if broken:
        reason = f": {problem.rstrip('.')}" if problem else ""
        first = f"⚠ This dataset has no calibration of its own and cannot use the calibration {where}{reason}. "
        replaces = "Solving gives it its own intrinsic calibration"
    else:
        first = f"⚠ This dataset uses the calibration {where}. "
        replaces = ("Solving gives it its own intrinsic calibration, which replaces the inherited one "
                    "for this dataset")
    return f"{first}{replaces}; it has no stereo calibration until you compute its extrinsic."


def calibration_broken_header(source: str, source_dataset: Optional[str], problem: str,
                              source_dir: Optional[Path] = None) -> str:
    """A calibration that cannot be used (``source``: a CalibrationSource value): the problem and
    how to fix it."""
    if source == "workspace_default":
        fix = (
            "Open the dataset that holds the calibration files and choose Workspace › Default "
            "Calibration › Set from current dataset… to set the default again, or clear the "
            "default there."
        )
    else:
        fix = (
            "Fix or delete its calibration files, or compute the calibration again. While any "
            "calibration file is in that folder, no other calibration is used."
        )
    return f"Calibration: {calibration_source_text(source, source_dataset, problem, source_dir=source_dir)}\n{fix}"


def calibration_imported_header(file: str) -> str:
    return (f"{_sentence(calibration_source_text('imported', file))}; not saved. The whole calibration "
            f"(every channel's intrinsics and the stereo extrinsic) comes from {file}")


def calibration_import_refused_message(problem: str, channels_key: str, extrinsic_key: str) -> str:
    """Import calibration data refused: why, and what an importable file holds.

    ``channels_key`` and ``extrinsic_key`` are the file's sections (the resolver's
    INTRINSIC_CHANNELS_KEY and IMPORT_EXTRINSIC_KEY).
    """
    config = get_config()
    return (
        f"The calibration was not imported: {problem}.\n\n"
        "An imported calibration replaces the whole calibration of this session, never part of "
        f"it, so the file must hold every channel's intrinsics ('{channels_key}', as in "
        f"{config.calibration_intrinsic_filename}) and the stereo extrinsic ('{extrinsic_key}', "
        f"as in {config.calibration_extrinsic_filename})."
    )


def _holder_lines(holders: Sequence[str]) -> str:
    return "\n".join(f"• {holder}" for holder in holders)


def dataset_in_use_message(name: str, holders: Sequence[str]) -> str:
    """Another program on this computer holds the dataset (one line per holder)."""
    return (
        f"'{name}' is open in another program, which may be changing it:\n"
        f"{_holder_lines(holders)}\n\n"
        f"Choose '{BUTTON_OPEN_WHEN_FREE}' to open it here as soon as that program closes it "
        "or finishes, or Cancel to keep working on what is open now."
    )


def foreign_lock_message(name: str, holders: Sequence[str]) -> str:
    """The dataset's lock names a program on another computer (one line per holder)."""
    return (
        f"'{name}' is marked as open on another computer:\n"
        f"{_holder_lines(holders)}\n\n"
        f"The lock file ({get_config().dataset_lock_filename}) was most likely copied along with "
        "the dataset, from a backup or a synced disk. This computer cannot tell whether that "
        "program still uses this copy. If it does not, take the lock over to open the dataset here."
    )


def take_over_confirmation(name: str) -> str:
    return (
        f"Take over '{name}'?\n\n"
        "Do it only if no program on the other computer is changing this copy of the dataset: "
        "if one is, its changes and yours would overwrite each other."
    )


def lock_unavailable_message(name: str, reason: str, *, action: str = "opened",
                             child: Optional[str] = None) -> str:
    """The dataset cannot be locked, so it is not ``action`` (opened, reset, ...).

    ``child``: for a collection, the dataset in it that could not be locked.
    """
    what = "it cannot" if child is None else f"its dataset '{child}' cannot"
    return (
        f"'{name}' cannot be {action}: {what} be marked as in use. Usually its folder is "
        "read-only or you have no permission to write in it; some network disks do not "
        "support file locks either.\n\n"
        f"Every dataset open here is marked as in use (a {get_config().dataset_lock_filename} "
        "file in its folder), so that command-line tools do not change it at the same time, and "
        "the viewer saves its marks there. There is no read-only mode: copy the dataset to a "
        "writable local folder, or make its folder writable, and try again.\n\n"
        f"Details: {reason}."
    )


def waiting_for_dataset_message(name: str) -> str:
    return f"Waiting for '{name}' to be free… It opens when the other program releases it."


def disk_conflict_message(conflicts: Sequence[Tuple[str, Optional[str]]], *, is_open: bool) -> str:
    """Another program changed datasets' saved marks while the viewer had them in memory.

    ``conflicts``: (dataset name, name of the hidden file the changes made here were saved to,
    or None when that file could not be written either). ``is_open``: one of them is still
    open here, so the dialog offers to reload it.
    """
    names = ", ".join(f"'{name}'" for name, _ in conflicts)
    kept = [(name, copy) for name, copy in conflicts if copy is not None]
    lost = [name for name, copy in conflicts if copy is None]
    text = (
        f"Another program changed the saved marks, calibration and notes of {names} after "
        "they were read here. Nothing was overwritten: the file in the dataset folder keeps the "
        "other program's changes."
    )
    if len(kept) == 1 and len(conflicts) == 1:
        text += (f" The changes made here were saved to a separate hidden file, {kept[0][1]}, "
                 "in the same folder.")
    elif kept:
        text += (" The changes made here were saved to separate hidden files in the same folders: "
                 + "; ".join(f"'{name}': {copy}" for name, copy in kept) + ".")
    if lost:
        text += (" The changes made here to " + ", ".join(f"'{name}'" for name in lost)
                 + " could NOT be saved to a separate file (the folder could not be written): "
                 "they exist only in this window.")
    them, they = ("them", "they are") if len(conflicts) > 1 else ("it", "it is")
    text += (f"\n\nChanges to {names} are not saved in the dataset folder until {they} read "
             "again; meanwhile each save goes to the hidden file instead (and retries it if it "
             "could not be written).")
    if not is_open:
        return text + f" Open {them} again to continue working on {them}."
    if lost:
        return text + (
            f" Choose '{BUTTON_RELOAD_NOW}' to show the other program's version and DISCARD the "
            f"changes made here that could not be saved, or '{BUTTON_RELOAD_LATER}' to keep them "
            "on screen."
        )
    return text + (
        f" Choose '{BUTTON_RELOAD_NOW}' to show the other program's version (what was changed "
        f"here stays only in the hidden file), or '{BUTTON_RELOAD_LATER}' to keep working on "
        "the current view."
    )


def _kept_in_copies(copies: Sequence[Tuple[str, Optional[str]]]) -> str:
    """Where the changes made here to datasets that are not saved are: their hidden copies."""
    text = ""
    kept = [(name, copy) for name, copy in copies if copy is not None]
    lost = [name for name, copy in copies if copy is None]
    if kept:
        text += (" The latest changes made here are in hidden files in the same folder: "
                 + "; ".join(f"'{name}': {copy}" for name, copy in kept) + ".")
    if lost:
        text += (" The changes made here to " + ", ".join(f"'{name}'" for name in lost)
                 + " could NOT be saved anywhere and are lost when the window closes.")
    return text


def not_saved_on_close_message(conflicts: Sequence[Tuple[str, Optional[str]]] = (),
                               unreadable: Sequence[Tuple[str, Optional[str]]] = ()) -> str:
    """Closing while datasets are not saved in their folder (ImageViewer._warn_not_saved_on_close).

    ``conflicts``: (dataset name, name of the hidden file holding the latest changes made
    here, or None when it could not be written), for files another program changed;
    ``unreadable``: the same, for files that could not be read when they were opened. (Changes
    that could not be saved anywhere are asked about before: unsaved_changes_message.)
    """
    parts = []
    if conflicts:
        names = ", ".join(f"'{name}'" for name, _ in conflicts)
        parts.append(f"The changes made here to {names} were not saved in the dataset folder: another "
                     "program changed it after it was read here, and its version was kept."
                     + _kept_in_copies(conflicts))
    if unreadable:
        names = ", ".join(f"'{name}'" for name, _ in unreadable)
        parts.append(f"The changes made here to {names} were not saved in the dataset folder: its "
                     f"{get_config().dataset_cache_filename} could not be read, and it was kept as it is."
                     + _kept_in_copies(unreadable))
    return "\n\n".join(parts)



def cache_unreadable_message(files: Sequence[Tuple[str, str]]) -> str:
    """Datasets opened although their .image_labels.yaml cannot be read (ImageViewer).

    ``files``: (path of the file, why it cannot be read).
    """
    listed = "\n".join(f"{path} ({why})" for path, why in files)
    it = "it" if len(files) == 1 else "each"
    return (f"The saved marks, calibration and notes cannot be read from:\n{listed}\n\n"
            f"Nothing was overwritten: {it} is kept as it is, and is not saved while it cannot be "
            "read. The dataset opens without what it holds; the changes made here are saved to a "
            f"separate hidden file in the same folder ({get_config().dataset_cache_filename}"
            f"{get_config().dataset_conflict_infix}…) instead. "
            "Fix or remove the file and open the dataset again to work on it normally.")


TITLE_DATASET_INCOMPLETE = "Incomplete dataset"


def no_pattern_templates_message(patterns_dir: Path) -> str:
    """Why a pattern sweep did not run: no template image could be read in ``patterns_dir``."""
    return f"no pattern template in {patterns_dir}: nothing was compared"


def incomplete_dataset_line(problems: Sequence[str]) -> str:
    """Why the missing pairs of a dataset were not tagged (DatasetLoader.channel_problems)."""
    return f"incomplete dataset ({'; '.join(problems)}): its missing pairs are not tagged"


def incomplete_dataset_message(datasets: Sequence[Tuple[str, Sequence[str]]]) -> str:
    """Datasets opened with a channel folder missing, empty or unreadable (ImageViewer).

    ``datasets``: (dataset name, its problems).
    """
    listed = "\n".join(f"{name}: {'; '.join(problems)}" for name, problems in datasets)
    return (f"Some images have no pair because a whole channel is missing or cannot be read:\n{listed}\n\n"
            "Their pairs are not tagged as missing_pair, so nothing is deleted for it. Copy the "
            "missing images or fix the folder (permissions, a disk not mounted), then open the "
            "dataset again.")


def workspace_schema_not_copied_message(workspace_copy: Path) -> str:
    """A label schema was loaded but could not replace the workspace's copy (copy_yaml logged
    why), which every dataset of the workspace reads when it opens."""
    return (f"The label schema was loaded, but it could not be copied to the workspace:\n{workspace_copy}\n\n"
            "That file was left as it was (the log says why), and the datasets of this workspace "
            "still read it when they open. Fix the cause (free space, permissions), then use "
            "\u201cReload labels config from source\u201d.")


def save_failed_message(names: Sequence[str]) -> str:
    """Status of a save that could not be written: kept in memory, retried by the next save."""
    return (f"Not saved: {', '.join(names)} could not be written (the log says why). "
            "The next save tries again.")


# Answers of the question about changes that could not be saved when a dataset closes
# (frontend/widgets/unsaved_changes_dialog.py).
BUTTON_SAVE_COPY = "Save a copy in another folder…"
BUTTON_DISCARD_CHANGES = "Discard changes and continue"
TITLE_SAVE_COPY = "Save a copy of the changes in…"


def unsaved_changes_message(names: Sequence[str]) -> str:
    """Closing datasets (another one opened, another workspace, a workspace operation, the app)
    whose changes could not be saved, also when tried again."""
    listed = ", ".join(f"'{name}'" for name in names)
    return (f"The changes made here to {listed} could not be saved: the dataset file could not be "
            "written, also when tried again (the log says why).\n\n"
            "Retry: try again (after freeing space or reconnecting the disk).\n"
            f"{BUTTON_SAVE_COPY}: keep them in a file in a folder you choose.\n"
            f"{BUTTON_DISCARD_CHANGES}: lose them.\n"
            "Cancel: keep the dataset open, with its changes.")


def discard_changes_confirmation(names: Sequence[str]) -> str:
    """Confirmation of "Discard changes and continue"."""
    listed = ", ".join(f"'{name}'" for name in names)
    return f"Discard the changes made here to {listed}? They are saved nowhere and cannot be recovered."


def recovery_copies_message(copies: Sequence[Path]) -> str:
    """Changes that could not be saved into their datasets, kept where the user chose."""
    listed = "\n".join(str(path) for path in copies)
    return (f"The changes were kept in:\n{listed}\n\nEach file is in the format of the dataset's "
            f"{get_config().dataset_cache_filename}: copy it over that file, once it can be written, to "
            "get them back (a file ending in "
            f"{get_config().dataset_conflict_corners_suffix} next to it holds corner files: each entry is "
            "the content of calibration/<image>.yaml).")


def recovery_copy_failed_message(folder: Path, names: Sequence[str]) -> str:
    """A copy of changes that could not be saved could not be written either."""
    listed = ", ".join(f"'{name}'" for name in names)
    return f"The changes made here to {listed} could not be written to {folder} either (the log says why)."


def _skipped_summary(names: Sequence[str], why: str, *, noun: str = "dataset") -> str:
    plural = noun if len(names) == 1 else f"{noun}s"
    return f"{len(names)} {plural} skipped, {why}: {', '.join(names)}"


# Why an operation skipped a dataset it could not lock: one wording per DatasetWriteStatus,
# shared by the final summaries below and the sweep's progress label (dataset_skipped_label).
_IN_USE_WHY = "in use by another program"
_FOREIGN_WHY = "marked as open on another computer"
_UNAVAILABLE_WHY = "cannot be locked (read-only or no permission)"
# Without the file name (the open warning and the log give its path): a label has no "_".
_UNREADABLE_WHY = "its saved marks, calibration and notes cannot be read (the file is kept as it is: fix or remove it)"
_CHANGES_NOT_SAVED_WHY = "its changes could not be saved, so its file does not hold what was shown"


def datasets_in_use_summary(names: Sequence[str]) -> str:
    """Datasets an operation skipped because another program held them."""
    return _skipped_summary(names, _IN_USE_WHY)


def datasets_foreign_lock_summary(names: Sequence[str]) -> str:
    """Datasets an operation skipped because their lock names a program on another computer."""
    return _skipped_summary(names, f"{_FOREIGN_WHY} (open it in the viewer to take the lock over)")


def datasets_unavailable_summary(names: Sequence[str]) -> str:
    """Datasets an operation skipped because they cannot be locked (read-only, no permission)."""
    return _skipped_summary(names, _UNAVAILABLE_WHY)


def datasets_unreadable_summary(names: Sequence[str]) -> str:
    """Datasets an operation skipped because their .image_labels.yaml cannot be read."""
    return _skipped_summary(names, _UNREADABLE_WHY)


# Why a dataset's save was not written (cache_service: a conflict, a refused save, a write error).
NOT_SAVED_WHY = "changed on disk by another program or could not be written (the log says which)"


def datasets_not_saved_summary(names: Sequence[str]) -> str:
    """Datasets an operation changed but could not save."""
    plural = "dataset" if len(names) == 1 else "datasets"
    return f"{len(names)} {plural} not saved, {NOT_SAVED_WHY}: {', '.join(names)}"


def changes_not_saved_skipped_summary(names: Sequence[str]) -> str:
    """Datasets an operation on what was shown skipped: closed without their changes (copied
    elsewhere or discarded), their file on disk is not what was confirmed."""
    return _skipped_summary(names, _CHANGES_NOT_SAVED_WHY)


def note_not_saved_message() -> str:
    """Status of a note typed in the workspace table whose save was not written."""
    return f"Note not saved: {NOT_SAVED_WHY}"


def note_kept_message(name: str) -> str:
    """A note typed in the workspace table that could not be saved when another row was selected."""
    return (f"The note of '{name}' could not be saved ({NOT_SAVED_WHY}). It is kept: select "
            f"'{name}' again to see it, and its next edit saves it again.")


def note_unreadable_message() -> str:
    """Status of a note typed in the workspace table for a dataset whose file cannot be read."""
    return f"Note not saved: {_UNREADABLE_WHY}"


def folders_open_here_summary(names: Sequence[str]) -> str:
    """Folders an operation left alone because this viewer has them open."""
    return _skipped_summary(names, "open in this viewer", noun="folder")


# Why a workspace sweep skipped a dataset, by DatasetWriteStatus value: only the statuses of a
# dataset the sweep did not run on (the label shows the sweep's results otherwise).
_SKIP_REASONS = {
    "not_loaded": "could not be loaded",
    "in_use": _IN_USE_WHY,
    "foreign": _FOREIGN_WHY,
    "unavailable": _UNAVAILABLE_WHY,
    "unreadable": _UNREADABLE_WHY,
    "changes_not_saved": _CHANGES_NOT_SAVED_WHY,
}


def dataset_skip_reason(status: str) -> str:
    """Why a dataset was skipped, e.g. "in use by another program"; ``status`` is a
    DatasetWriteStatus value of a skipped dataset (or the same dataset_lock.LockRefusal value)."""
    return _SKIP_REASONS[status]


def dataset_skipped_label(name: str, status: str) -> str:
    """Progress label of a dataset a workspace sweep skipped; ``status`` is a DatasetWriteStatus value."""
    return f"Skip {name}: {dataset_skip_reason(status)}"


def dataset_display_name(path: Path, root: Optional[Path] = None) -> str:
    """A dataset's name in skip reports: its path under ``root`` (collection/dataset), else its folder name."""
    if root is not None:
        try:
            return Path(path).relative_to(root).as_posix()
        except ValueError:
            pass
    return Path(path).name


def with_skipped_datasets(message: str, in_use: Sequence[str] = (), unavailable: Sequence[str] = (),
                          not_saved: Sequence[str] = (), *, foreign: Sequence[str] = (),
                          unreadable: Sequence[str] = (), changes_not_saved: Sequence[str] = (),
                          open_here: Sequence[str] = (), separator: str = ". ") -> str:
    """An operation's message plus the datasets it skipped or could not save, and the folders it
    left alone because this viewer has them open (status bar: ". ", dialogs: newlines)."""
    parts = [message]
    if in_use:
        parts.append(datasets_in_use_summary(in_use))
    if foreign:
        parts.append(datasets_foreign_lock_summary(foreign))
    if unavailable:
        parts.append(datasets_unavailable_summary(unavailable))
    if unreadable:
        parts.append(datasets_unreadable_summary(unreadable))
    if changes_not_saved:
        parts.append(changes_not_saved_skipped_summary(changes_not_saved))
    if not_saved:
        parts.append(datasets_not_saved_summary(not_saved))
    if open_here:
        parts.append(folders_open_here_summary(open_here))
    return separator.join(parts)

