"""Copy a workspace for the documentation captures, without the source's run-time state.

capture_screenshots.py opens the copy in the real app, so the copy leaves out what belongs to
the source's own runs: the pending autolabel suggestions (labels/suggestions/) and the run
registry next to them, the dataset lock files and the conflict copies of a dataset cache.
Otherwise the screenshots and the README animations would show the pending boxes of whatever
autolabel run the source has.

No Qt and no argument parsing, so the tests import it; needs src/ on sys.path.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Iterable, Set

from backend.dataset_layout import CHANNEL_DIR_NAMES
from config import get_config

_CONFIG = get_config()

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def copy_ignore(folder: str, names: Iterable[str]) -> Set[str]:
    """Return the entries of `folder` the copy leaves out (a shutil.copytree ignore callable).

    Anywhere: dataset lock files and dataset cache conflict copies. In a labels/ folder: the
    suggestions/ folder and the autolabel run registry.
    """
    ignored = {name for name in names
               if name == _CONFIG.dataset_lock_filename or _CONFIG.dataset_conflict_infix in name}
    if Path(folder).name == _CONFIG.labels_dir:
        ignored |= {_CONFIG.suggestions_dir, _CONFIG.autolabel_runs_filename} & set(names)
    return ignored


def copy_workspace(source: Path, target: Path) -> None:
    """Copy `source` into `target` (which must not exist), leaving out what copy_ignore names."""
    shutil.copytree(source, target, ignore=copy_ignore)


def link_images_copy_rest(source: Path, target: Path) -> None:
    """Copy `source` into `target` as copy_workspace does, but link the channel images instead."""
    for folder, dirs, files in os.walk(source):
        ignored = copy_ignore(folder, dirs + files)
        dirs[:] = [name for name in dirs if name not in ignored]
        folder_path = Path(folder)
        dest = target / folder_path.relative_to(source)
        dest.mkdir(parents=True, exist_ok=True)
        for name in files:
            if name in ignored:
                continue
            src = folder_path / name
            if folder_path.name in CHANNEL_DIR_NAMES and src.suffix.lower() in IMAGE_SUFFIXES:
                (dest / name).symlink_to(src.resolve())
            else:
                shutil.copy2(src, dest / name)
