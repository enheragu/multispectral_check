"""Filesystem loader for dataset images, metadata, and trash operations.

Discovers LWIR/visible pairs, caches metadata, and handles moving or restoring files.
"""

import logging
import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from PIL import Image

from backend.dataset_layout import CHANNEL_DIR_NAMES, MANAGED_SUBDIRS
from common.provenance import ORIGIN_MANUAL, stamp
from common.reasons import reason_matches
from common.yaml_utils import YamlReadError, load_yaml, save_yaml
from config import get_config


IMAGE_EXTS = ('.jpg', '.jpeg', '.png')
logger = logging.getLogger(__name__)

# cv2.imread flags for every image read. The EXIF orientation is ignored: the viewer (QPixmap),
# the PIL header size (image_size) and the exporter's IMREAD_UNCHANGED read all give the stored,
# unrotated image, while cv2.imread with its default or GRAYSCALE flags would rotate it. One rule
# keeps pixel coordinates (corners, boxes, sizes) in the same frame everywhere.
IMREAD_COLOR_FLAGS = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
IMREAD_GRAY_FLAGS = cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION


def read_image_file(path: Path, *, gray: bool = False) -> Optional[np.ndarray]:
    """Decode an image file as BGR, or one channel with gray=True, ignoring EXIF orientation.

    The single cv2.imread for images (IMREAD_COLOR_FLAGS / IMREAD_GRAY_FLAGS). A dataset image is
    read through its source (DatasetLoader.read_image / Collection.read_image), which resolves the
    base; this path-level read is for DatasetLoader.read_image itself and for files that belong to
    no dataset (the pattern templates). Returns None when the file cannot be decoded.
    """
    return cv2.imread(str(path), IMREAD_GRAY_FLAGS if gray else IMREAD_COLOR_FLAGS)


def list_channel_bases(dataset_dir: Path, channel: str, *,
                       errors: Optional[List[OSError]] = None) -> Set[str]:
    """Return the image bases under dataset_dir/<channel>/, nested subfolders included.

    A base is the image path relative to the channel folder, without extension and with the
    channel's own "<channel>_" file-name prefix stripped (lwir/sub/lwir_0001.png -> "sub/0001").
    to_delete/ subfolders are skipped. os.walk takes file types from the directory listing,
    so this costs no stat per file. A missing channel folder gives an empty set. A folder that
    cannot be listed (permissions, a mount that went away) is skipped too; ``errors``, when
    given, receives its error, so the caller can tell it from a folder without images.
    """
    channel_dir = Path(dataset_dir) / channel
    trash_name = get_config().to_delete_dir
    bases: Set[str] = set()

    def on_error(error: OSError) -> None:
        missing_folder = (isinstance(error, (FileNotFoundError, NotADirectoryError))
                          and Path(error.filename) == channel_dir)
        if errors is not None and not missing_folder:
            errors.append(error)

    for current, dirs, files in os.walk(channel_dir, onerror=on_error):
        dirs[:] = [d for d in dirs if d != trash_name]
        rel_parent = Path(current).relative_to(channel_dir)
        for name in files:
            stem, ext = os.path.splitext(name)
            if ext.lower() in IMAGE_EXTS:
                bases.add(_channel_base(rel_parent, stem, channel))
    return bases


def _channel_base(rel_parent: Path, stem: str, channel: str) -> str:
    """The base of the image ``stem`` in the subfolder ``rel_parent`` of a channel folder (or of
    its trash): the channel's "<channel>_" file-name prefix is stripped (see list_channel_bases)."""
    prefix = f"{channel}_"
    if stem.startswith(prefix):
        stem = stem[len(prefix):]
    return stem if rel_parent == Path(".") else str(rel_parent / stem)


def _image_file(folder: Path, stem: str) -> Optional[Path]:
    """The file of ``folder`` named ``stem`` plus an extension of IMAGE_EXTS (any case), or None.

    The name is compared whole, never as a pattern: "100" does not match "100.5.png", and a
    stem with glob characters ("img[1]") matches itself. When several extensions exist for
    one stem, the first name in sorted order is taken, so the choice does not depend on the
    order the folder is listed in.
    """
    try:
        with os.scandir(folder) as entries:
            names = sorted(entry.name for entry in entries
                           if os.path.splitext(entry.name)[0] == stem
                           and os.path.splitext(entry.name)[1].lower() in IMAGE_EXTS
                           and entry.is_file())
    except (FileNotFoundError, NotADirectoryError):
        return None
    return folder / names[0] if names else None


class DatasetLoader:
    def __init__(self, root_dir: str):
        self.root_dir = Path(root_dir)
        self.lwir_dir = self.root_dir / "lwir"
        self.vis_dir = self.root_dir / "visible"
        self.to_delete_dir = self.root_dir / get_config().to_delete_dir
        self.image_bases: List[str] = []
        self.metadata_cache: Dict[str, Dict] = {}
        # Image path -> (mtime_ns, (width, height)); a rewritten file is read again.
        self._image_size_cache: Dict[str, Tuple[int, Tuple[int, int]]] = {}
        self.channel_map: Dict[str, Set[str]] = {}
        self._missing_counts_cache: Optional[Dict[str, int]] = None
        self.companion_dirs: List[str] = []
        # Channel -> why its folder could not be read whole (load_dataset)
        self.unreadable_channels: Dict[str, str] = {}

    def _discover_companion_dirs(self) -> List[str]:
        """Return names of extra synchronized data directories (e.g. lidar_range, odom, dht22).

        Any subdirectory that is not in MANAGED_SUBDIRS and contains at least one
        file is considered a companion dir.  Files in companion dirs follow the same
        base-name convention as lwir/visible images and are moved together on delete.
        """
        found: List[str] = []
        if not self.root_dir.is_dir():
            return found
        for entry in sorted(self.root_dir.iterdir()):
            if not entry.is_dir() or entry.name in MANAGED_SUBDIRS:
                continue
            if any(entry.iterdir()):  # non-empty directory
                found.append(entry.name)
        return found

    def load_dataset(self) -> bool:
        self.image_bases.clear()
        self.metadata_cache.clear()
        self._image_size_cache.clear()
        self.channel_map.clear()
        self._missing_counts_cache = None
        self.unreadable_channels = {}
        self.companion_dirs = self._discover_companion_dirs()

        for channel in CHANNEL_DIR_NAMES:
            errors: List[OSError] = []
            for base in list_channel_bases(self.root_dir, channel, errors=errors):
                self.channel_map.setdefault(base, set()).add(channel)
            if errors:
                self.unreadable_channels[channel] = f"{errors[0].strerror or errors[0]}: {errors[0].filename}"
                logger.warning("Cannot read %s/ of %s: %s", channel, self.root_dir, errors[0])

        self.image_bases = sorted(self.channel_map.keys())
        return len(self.image_bases) > 0

    def channel_problems(self) -> List[str]:
        """Why the missing pairs of this dataset cannot be told: a channel folder that could
        not be read whole, or a channel without any image while the other has some (its
        folder is missing, or still being copied). Every pair would look incomplete, so the
        missing-pair sweep tags none of them (DatasetSession._auto_mark_missing_pairs). Empty
        when there is no such problem, or no image at all."""
        problems = [f"{channel}/ cannot be read ({why})" for channel, why in self.unreadable_channels.items()]
        if self.channel_map:
            problems += [f"no image in {channel}/" for channel in CHANNEL_DIR_NAMES
                         if channel not in self.unreadable_channels
                         and not any(channel in channels for channels in self.channel_map.values())]
        return problems

    def missing_channel_counts(self) -> Dict[str, int]:
        if self._missing_counts_cache is None:
            counts = {"lwir": 0, "visible": 0}
            for channels in self.channel_map.values():
                if "lwir" not in channels:
                    counts["lwir"] += 1
                if "visible" not in channels:
                    counts["visible"] += 1
            self._missing_counts_cache = counts
        return dict(self._missing_counts_cache)

    def get_image_path(self, base: str, type_dir: str) -> Optional[Path]:
        """The image file of ``base`` in a channel, or None when it has none.

        The exact inverse of list_channel_bases: the file in the base's subfolder whose name
        is the base's last part, bare or with the "<channel>_" prefix, plus an extension of
        IMAGE_EXTS in any case. Nothing else matches: base "100" is never "100.5.png".
        """
        img_dir = self.lwir_dir if type_dir == "lwir" else self.vis_dir
        base_path = Path(base)
        folder = img_dir / base_path.parent
        for stem in (base_path.name, f"{type_dir}_{base_path.name}"):
            resolved = _image_file(folder, stem)
            if resolved is not None:
                return resolved
        return None

    def read_image(self, base: str, type_dir: str, *, gray: bool = False) -> Optional[np.ndarray]:
        """Decode the image of base in a channel: BGR, or one channel with gray=True.

        Reads through read_image_file, so the EXIF orientation is ignored, as in the viewer
        (QPixmap does not apply it), and pixel coordinates match the displayed image and
        image_size. Returns None when the channel has no image or the file cannot be decoded.
        """
        img_path = self.get_image_path(base, type_dir)
        if img_path is None:
            return None
        image = read_image_file(img_path, gray=gray)
        if image is None:
            logger.warning("Failed to decode image %s", img_path)
        return image

    def image_size(self, base: str, type_dir: str) -> Optional[Tuple[int, int]]:
        """Return (width, height) of the image of base in a channel, as the viewer shows it.

        Reads only the file header (PIL, no EXIF rotation, like read_image) and caches the
        result per path and modification time. Returns None when the channel has no image or
        the file cannot be read.
        """
        img_path = self.get_image_path(base, type_dir)
        if img_path is None:
            return None
        cache_key = str(img_path)
        try:
            mtime_ns = img_path.stat().st_mtime_ns
            cached = self._image_size_cache.get(cache_key)
            if cached is not None and cached[0] == mtime_ns:
                return cached[1]
            with Image.open(img_path) as image:
                size = image.size
        except OSError as exc:
            logger.warning("Failed to read image size of %s: %s", img_path, exc)
            return None
        self._image_size_cache[cache_key] = (mtime_ns, size)
        return size

    def get_metadata(self, base: str, type_dir: str) -> Optional[Dict]:
        img_path = self.get_image_path(base, type_dir)
        if not img_path:
            return None

        yaml_path = img_path.with_suffix('.yaml')
        cache_key = str(yaml_path)
        if cache_key in self.metadata_cache:
            return self.metadata_cache[cache_key]

        if yaml_path.exists():
            try:
                # Raw: shown as written ("imgName: 000730", not the octal 472).
                data = load_yaml(yaml_path, raw=True)
                self.metadata_cache[cache_key] = data
                return data
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to parse metadata %s: %s", yaml_path, exc)
        return None

    def _companion_files(self, base: str) -> List[Tuple[str, Path]]:
        """(companion folder, file) for each companion file of ``base``.

        A companion file is named ``<base name>.<extension>`` (any extension, also a double
        one such as ``.pcd.gz``) and sits in the base's own subfolder of the companion folder.
        The name is compared whole, never as a glob pattern. A file that also fits a longer
        base belongs to that base: ``100.5.npy`` goes with base ``100.5``, not with ``100``.
        """
        base_path = Path(base)
        prefix = base_path.name + "."
        longer = [other for other in self.channel_map if other.startswith(base + ".")]
        found: List[Tuple[str, Path]] = []
        for companion in self.companion_dirs:
            folder = self.root_dir / companion / base_path.parent
            if not folder.is_dir():
                continue
            for src in sorted(folder.iterdir()):
                if not src.name.startswith(prefix) or not src.is_file():
                    continue
                as_base = (base_path.parent / src.name).as_posix()
                if any(as_base.startswith(other + ".") for other in longer):
                    continue
                found.append((companion, src))
        return found

    def delete_entry(self, base: str, mark: Dict[str, Any]) -> bool:
        """Move the pair of ``base`` and its companion files to to_delete/.

        ``mark`` is the base's own marks entry ({reason, auto, provenance}); it is written
        to the delete record (see _write_delete_reason).
        """
        move_plan: List[Dict[str, Any]] = []  # Usar Any para aceptar Path y bool
        for type_dir in CHANNEL_DIR_NAMES:
            img_path = self.get_image_path(base, type_dir)
            if not img_path or not img_path.exists():
                continue
            destination = self._compute_to_delete_destination(img_path, type_dir)
            if destination is None:
                return False
            move_plan.append({"src": img_path, "dst": destination, "type": type_dir})
            yaml_path = img_path.with_suffix('.yaml')
            if yaml_path.exists():
                yaml_destination = self._compute_to_delete_destination(yaml_path, type_dir)
                if yaml_destination is None:
                    return False
                move_plan.append({
                    "src": yaml_path,
                    "dst": yaml_destination,
                    "type": type_dir,
                    "yaml": True,
                })

        for companion, src in self._companion_files(base):
            destination = self._compute_to_delete_destination(src, companion)
            if destination is None:
                return False
            move_plan.append({"src": src, "dst": destination, "type": companion})

        if not move_plan:
            return False
        performed: List[Dict[str, Any]] = []
        try:
            for step in move_plan:
                src = step["src"]
                dst = step["dst"]
                cache_key = str(src) if step.get("yaml") else None
                src.rename(dst)
                performed.append(step)
                if cache_key:
                    self.metadata_cache.pop(cache_key, None)
        except OSError as exc:
            logger.error("Failed to move files for %s: %s", base, exc)
            self._undo_moves(performed)
            return False
        # A pair is in the trash only with its delete record: without it, restoring by reason
        # would never find the pair, and the caller would report it moved with nothing to
        # bring its tag back. A record that cannot be written moves the pair back.
        if not self._write_delete_reason(base, mark, [step["dst"] for step in performed]):
            self._undo_moves(performed)
            return False
        if base in self.image_bases:
            self.image_bases.remove(base)
        self._missing_counts_cache = None
        return True

    @staticmethod
    def _undo_moves(performed: List[Dict[str, Any]]) -> None:
        """Move back the files of a delete_entry that did not complete, last moved first."""
        for step in reversed(performed):
            try:
                step["dst"].rename(step["src"])
            except OSError as rollback_exc:
                logger.error("Rollback failed for %s: %s", step["dst"], rollback_exc)

    def restore_from_trash(self) -> int:
        """Move every trashed file back; return how many pairs came back.

        A pair counts when an image of either channel came back, so a missing pair (one
        image only) counts too: it is back, and its archived state must come back with it.
        """
        restored = self._restore_category("lwir") | self._restore_category("visible")

        # Restore companion dirs: any to_delete subdir that is not a managed channel
        _managed_trash = {"lwir", "visible", "reasons"}
        if self.to_delete_dir.is_dir():
            for entry in self.to_delete_dir.iterdir():
                if entry.is_dir() and entry.name not in _managed_trash:
                    self._restore_companion(entry.name)

        if restored:
            self.load_dataset()
        return len(restored)

    def restore_from_trash_by_reason(self, reason: str) -> int:
        """Restore only the trashed bases whose recorded delete reason matches ``reason``.

        Moves back the files that delete_entry recorded for each base (both channels,
        their metadata, and the companion files) in the same way as restore_from_trash,
        then removes the record of each restored base. Returns the number of bases restored.
        """
        restored = 0
        for record_path, files in self._trash_records_for_reason(reason):
            if not self._restore_recorded_files(files):
                continue
            restored += 1
            try:
                record_path.unlink()
            except OSError as exc:
                logger.error("Failed to remove delete reason %s: %s", record_path, exc)
        if restored:
            self.load_dataset()
        return restored

    def has_trashed_images(self) -> bool:
        """True if to_delete/ holds any image, even when the dataset has no pair left."""
        return self.to_delete_dir.is_dir() and any(
            path.is_file() and path.suffix.lower() in IMAGE_EXTS
            for path in self.to_delete_dir.rglob("*")
        )

    def count_trash_pairs(self) -> int:
        """Trashed pairs: the bases with an image of either channel in the trash (as
        restore_from_trash counts them, a missing pair included)."""
        return len(self.trash_bases())

    def trash_bases(self) -> Set[str]:
        """The bases with an image of either channel in the trash (count_trash_pairs)."""
        return {self._trash_base(path, channel)
                for channel in CHANNEL_DIR_NAMES for path in self._trash_images(channel)}

    def remove_trash_records(self) -> int:
        """After a full restore (a reset): delete the delete records and the empty folders of
        to_delete/; return how many files that were not restored are left in it (images and
        their companion files: the records kept with them are not counted).

        Nothing else is deleted: a file that could not be restored stays, with the record that
        names it, so a later restore can still bring it back. So does a record that cannot be
        read, is malformed or names no file (logged): what it names cannot be told, so it may
        be the only record of a pair still in the trash. to_delete/ goes only when empty.
        """
        reasons_dir = self.to_delete_dir / "reasons"
        if reasons_dir.is_dir():
            for record_path in list(reasons_dir.rglob("*.yaml")):
                try:
                    named = self._record_paths(load_yaml(record_path, strict=True))
                except (OSError, YamlReadError) as exc:
                    logger.warning("Kept delete record %s: it cannot be read (%s)", record_path, exc)
                    continue
                if not named:
                    logger.warning("Kept delete record %s: it names no trashed file", record_path)
                    continue
                if any(path.is_file() for path in named):
                    continue
                try:
                    record_path.unlink()
                except OSError as exc:
                    logger.error("Failed to remove delete record %s: %s", record_path, exc)
        left = 0
        if self.to_delete_dir.is_dir():
            for current, dirs, files in os.walk(self.to_delete_dir, topdown=False):
                if not Path(current).is_relative_to(reasons_dir):
                    left += len(files)
                if not files and not os.listdir(current):
                    try:
                        os.rmdir(current)
                    except OSError as exc:
                        logger.error("Failed to remove empty trash folder %s: %s", current, exc)
        return left

    def _compute_to_delete_destination(self, file_path: Path, category: str) -> Optional[Path]:
        # Keep the subfolder that the file has inside its channel or companion folder
        # (to_delete/lwir/seq1/b1.png), so that a restore puts it back there.
        try:
            relative_dir = file_path.parent.relative_to(self._category_dir(category))
        except ValueError:
            relative_dir = Path()
        target_dir = self.to_delete_dir / category / relative_dir
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.error("Failed to create to_delete directory %s: %s", target_dir, exc)
            return None
        destination = target_dir / file_path.name
        return self._unique_destination(destination)

    @staticmethod
    def _unique_destination(initial: Path) -> Path:
        destination = initial
        counter = 1
        while destination.exists():
            destination = initial.with_name(f"{initial.stem}_{counter}{initial.suffix}")
            counter += 1
        return destination

    def _write_delete_reason(self, base: str, mark: Dict[str, Any], files: List[Path]) -> bool:
        """Write the delete record of ``base`` under to_delete/reasons/; False if it could not.

        The record holds the whole ``mark`` (its provenance kept as it is) and the ``deleted``
        stamp. reason, source and timestamp repeat them for versions up to 0.11.2, which read
        only those: timestamp is deleted.at, a local time with UTC offset, so it sorts with
        the naive local timestamps those versions wrote (_trash_records_for_reason).
        """
        reason = mark["reason"]
        reasons_dir = self.to_delete_dir / "reasons"
        try:
            # A nested base ("sub/base") keeps its record under reasons/sub/.
            (reasons_dir / base).parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.error("Failed to create reasons dir %s: %s", reasons_dir, exc)
            return False
        deleted = stamp(ORIGIN_MANUAL)
        payload = {
            "base": base,
            "reason": reason,
            "source": "auto" if mark["auto"] else "user",
            "timestamp": deleted["at"],
            "mark": deepcopy(mark),
            "deleted": deleted,
            "files": [
                {
                    "path": self._relative_or_str(path),
                    "reason": reason,
                }
                for path in files
            ],
        }
        reason_path = reasons_dir / f"{base}.yaml"
        reason_path = self._unique_destination(reason_path)
        try:
            written = save_yaml(reason_path, payload)  # False on a write error (it logs it)
        except OSError as exc:
            logger.error("Failed to write delete record %s: %s", reason_path, exc)
            return False
        return written

    def _relative_or_str(self, path: Path) -> str:
        try:
            return str(path.relative_to(self.root_dir))
        except ValueError:
            return str(path)

    def _category_dir(self, category: str) -> Path:
        """Folder of a trash category in the dataset: a channel or a companion folder."""
        if category == "lwir":
            return self.lwir_dir
        if category == "visible":
            return self.vis_dir
        return self.root_dir / category

    def _restore_dir_for(self, trash_path: Path) -> Optional[Path]:
        """Return (and create) the folder a trashed file goes back to.

        A file at to_delete/{category}/{subfolders}/{name} goes back to the same subfolders of
        its category folder. Trash written by earlier versions has no subfolders.
        """
        parts = trash_path.relative_to(self.to_delete_dir).parts
        target_dir = self._category_dir(parts[0]).joinpath(*parts[1:-1])
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.error("Failed to create target dir %s: %s", target_dir, exc)
            return None
        return target_dir

    def _restore_file(self, src: Path, target_dir: Path) -> bool:
        """Move one trashed companion file back into target_dir."""
        destination = self._unique_destination(target_dir / src.name)
        try:
            src.rename(destination)
        except OSError as exc:
            logger.error("Failed to restore companion file %s: %s", src, exc)
            return False
        return True

    def _restore_image(self, image_path: Path, yaml_path: Optional[Path], target_dir: Path) -> bool:
        """Move one trashed image back into target_dir, with its metadata YAML next to it."""
        destination = self._unique_destination(target_dir / image_path.name)
        try:
            image_path.rename(destination)
        except OSError as exc:
            logger.error("Failed to restore %s: %s", image_path, exc)
            return False
        if yaml_path is not None and yaml_path.exists():
            yaml_destination = destination.with_suffix('.yaml')
            if yaml_destination.exists():
                yaml_destination = self._unique_destination(yaml_destination)
            try:
                yaml_path.rename(yaml_destination)
            except OSError as exc:
                logger.error("Failed to restore metadata %s: %s", yaml_path, exc)
        return True

    def _restore_companion(self, companion: str) -> None:
        """Restore all files from to_delete/{companion}/ back to {companion}/."""
        src_dir = self.to_delete_dir / companion
        if not src_dir.is_dir():
            return
        for src in [p for p in src_dir.rglob("*") if p.is_file()]:
            target_dir = self._restore_dir_for(src)
            if target_dir is not None:
                self._restore_file(src, target_dir)

    def _restore_category(self, category: str) -> Set[str]:
        """Move the images of channel ``category`` back from the trash; return their bases."""
        restored: Set[str] = set()
        for image_path in self._trash_images(category):
            target_dir = self._restore_dir_for(image_path)
            if target_dir is None:
                continue
            if self._restore_image(image_path, image_path.with_suffix('.yaml'), target_dir):
                restored.add(self._trash_base(image_path, category))
        return restored

    def _trash_images(self, category: str) -> List[Path]:
        """Images in to_delete/{category}/, including its subfolders."""
        src_dir = self.to_delete_dir / category
        if not src_dir.is_dir():
            return []
        return [p for p in src_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]

    def _trash_base(self, image_path: Path, channel: str) -> str:
        """The base of a trashed image of ``channel`` (to_delete/<channel>/<subfolders>/<file>)."""
        rel = image_path.relative_to(self.to_delete_dir / channel)
        return _channel_base(rel.parent, rel.stem, channel)

    def _record_paths(self, payload: Any) -> List[Path]:
        """The trash files a delete record names (to_delete/<category>/.../<file>), whether or
        not they are still there; none for a record that cannot be read or has no file list."""
        paths: List[Path] = []
        items = payload.get("files") if isinstance(payload, dict) else None
        for item in items if isinstance(items, list) else []:
            rel = item.get("path") if isinstance(item, dict) else None
            if not isinstance(rel, str):
                continue
            path = Path(rel) if Path(rel).is_absolute() else self.root_dir / rel
            try:
                parts = path.relative_to(self.to_delete_dir).parts
            except ValueError:
                continue
            if len(parts) >= 2 and parts[0] != "reasons":
                paths.append(path)
        return paths

    def _trash_records_for_reason(self, reason: str) -> List[Tuple[Path, List[Path]]]:
        """Return (record path, trashed files) for each trashed base deleted with ``reason``.

        delete_entry writes one record per base under to_delete/reasons/. A full restore
        leaves the records in place, so a base deleted again later has an older record
        that names the same trash files. Records are read newest first and each trashed
        file belongs only to the newest record that names it. Timestamps are local times
        (with a UTC offset since provenance, naive before), so their text sorts by time.
        """
        reasons_dir = self.to_delete_dir / "reasons"
        if not reasons_dir.is_dir():
            return []
        records = []
        for record_path in reasons_dir.rglob("*.yaml"):
            payload = load_yaml(record_path)
            if payload:
                records.append((str(payload.get("timestamp", "")), record_path, payload))
        records.sort(key=lambda item: item[0], reverse=True)

        claimed: Set[Path] = set()
        matching: List[Tuple[Path, List[Path]]] = []
        for _timestamp, record_path, payload in records:
            files: List[Path] = []
            # Only the files that are still in the trash.
            for path in self._record_paths(payload):
                if path in claimed or not path.is_file():
                    continue
                claimed.add(path)
                files.append(path)
            if files and reason_matches(payload.get("reason"), reason):
                matching.append((record_path, files))
        return matching

    def _restore_recorded_files(self, files: List[Path]) -> bool:
        """Restore the trashed files of one base. Returns True if an image was restored."""
        image_restored = False
        by_category: Dict[str, List[Path]] = {}
        for path in files:
            by_category.setdefault(path.relative_to(self.to_delete_dir).parts[0], []).append(path)
        for category, paths in by_category.items():
            if category not in CHANNEL_DIR_NAMES:
                for src in paths:
                    target_dir = self._restore_dir_for(src)
                    if target_dir is not None:
                        self._restore_file(src, target_dir)
                continue
            # One base has at most one image and one metadata YAML per channel.
            yaml_path = next((p for p in paths if p.suffix.lower() == ".yaml"), None)
            for image_path in (p for p in paths if p.suffix.lower() in IMAGE_EXTS):
                target_dir = self._restore_dir_for(image_path)
                if target_dir is not None and self._restore_image(image_path, yaml_path, target_dir):
                    image_restored = True
        return image_restored
