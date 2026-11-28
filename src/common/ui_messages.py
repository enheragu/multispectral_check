"""Shared UI strings and formatting helpers."""
from __future__ import annotations

from typing import Iterable, Sequence, Tuple

from config import APP_NAME, SUPPORT_EMAIL

DELETE_BUTTON_TEXT = "Delete selected"
RESTORE_ACTION_TEXT = "Restore from trash"
STATUS_NO_IMAGES = "No images"
MSG_LOAD_DATASET_FIRST = "Load a dataset first."
MSG_WORKSPACE_WRITE_RUNNING = "Workspace operation in progress…"
MSG_ALL_PAIRS_TRASHED = "All pairs are in the trash (to_delete). Use Dataset › Restore from trash."
MSG_WORKSPACE_WRITE_DEFERRED = (
    "A workspace operation is changing this dataset. It opens when the operation ends."
)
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
                "Open the workspace settings file, {workspace}/.workspace_config.yaml, in the system "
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
                "Remove the delete marks of every dataset, all at once or by reason. No files are moved.",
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
                "Set the calibration for datasets that have none of their own. The submenu sets it "
                "from the open dataset, clears it, or shows its details.",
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
                "draws the boxes of the other channel, projected onto this one with dashed lines.",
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
                "Remove delete marks, all at once or by reason. No files are moved.",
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
            ("Compute extrinsic transform", "Estimate the stereo transform from the pairs detected on both cameras."),
            (
                "Check calibration outliers",
                'Open the "Calibration outliers" dialog. It lists the reprojection error of each '
                "calibration image, so you can include or exclude images and solve again.",
            ),
            (
                "Check calibration report",
                "Show the latest matrices, reprojection errors, and charts. A result whose error stays "
                "above the outlier ceiling is marked Unreliable in red. The report can be exported as PDF.",
            ),
            (
                "Export calibration debug overlays",
                "Export images with the detected corners and the reprojection drawn on them.",
            ),
            ("Import calibration data", "Load calibration matrices from a YAML file generated elsewhere."),
        ],
    ),
    (
        "Labelling",
        [
            (
                "Configure model…",
                "Choose the detection model for automatic labeling from a list of six. The list has "
                "Grounding DINO (base or tiny), YOLO26 (large or small), a custom YOLO .pt file, "
                "and an ensemble of Grounding DINO and YOLO26. Only the custom model asks for a file.",
            ),
            (
                "Configure labels YAML…",
                "Choose the labels YAML file with the class schema. "
                "It is copied to the workspace root as labels_config.yaml.",
            ),
            (
                "Reload labels config from source",
                "Copy the original labels YAML file into the workspace again and reload it.",
            ),
            ("Run labelling on current", "Run the detection model on the current image of the detection channel."),
            (
                "Run labelling on dataset…",
                "Run the detection model on every image of the dataset, on the detection channel. "
                "With a collection open, it runs on every dataset in it.",
            ),
            (
                "Clear labels for current",
                "Delete the labels of the current pair in both channels. Labels are stored as YAML "
                "files in labels/visible/ and labels/lwir/ of the dataset.",
            ),
            (
                "Manual labelling mode",
                "Draw boxes by hand (Ctrl+L). Press, drag, and release to draw a box, then pick its "
                'class in the "New Label" dialog. Right-click a box to accept, edit, or delete it. '
                "Esc cancels a box being drawn.",
            ),
            (
                "Auto labelling mode",
                "Run the detection model on each image you open, once per image and channel "
                "(Ctrl+Shift+L). Right-click a box to accept, edit, or delete it.",
            ),
            (
                "Detection channel: VISIBLE / LWIR",
                "Switch the channel that the detection model runs on between visible and LWIR.",
            ),
            (
                "Inter-frame label attribute propagation",
                "Fill in missing label attributes from the previous and next frames, matching boxes "
                "by overlap and optical flow (toggle, on by default). It needs sequential images.",
            ),
            (
                "Label report…",
                "Show label statistics for the open dataset or collection, such as counts per class, "
                "channel, and source, and attribute distributions.",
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
        "accepted labels, dash-dot boxes are pending auto labels, and dashed boxes are projected "
        "from the other channel.",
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
                "Mark a pending auto label as reviewed. Editing a label also accepts it.",
            ),
            ("Accept all labels on this image", "Accept every pending auto label of the current image."),
            ("Edit label", "Change the class, box, or attributes of the label under the cursor."),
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
        "and wipe cached state. Labels and detected chessboard corners are kept, so images "
        "with corners stay calibration candidates."
    )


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

