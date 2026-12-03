"""Label storage and persistence for multispectral annotation system.

This module handles loading/saving labels per dataset and channel.

WHY SEPARATE FROM cache_data?
    Unlike marks/calibration (1 YAML file for entire dataset), labels are
    stored as individual files per image. This allows:
    - Efficient partial loading (only load labels when viewing an image)
    - Git-friendly diffs (one file per image, not monolithic)
    - Scalability (datasets can have thousands of labeled images)

Storage structure:
    workspace/
    ├── labels_config.yaml          # Workspace-wide label schema config
    └── dataset/
        └── labels/
            ├── visible/
            │   └── {base}.yaml     # Labels for visible images
            └── lwir/
                └── {base}.yaml     # Labels for LWIR images

Config resolution: label_types.resolve_labels_config.

Source of Truth:
    The label files on disk, which hold only boxes a person validated (reviewed or
    manual; detector output waits in labels/suggestions/, see suggestion_store). Every
    change of an image is written at once, with the file header (app version, schema
    version, time), and the read cache is checked against the file's stamp (inode,
    mtime, size), so a file rewritten by another program is read again.

    A label file that exists but cannot be read raises LabelFileError on every access,
    so a later change never overwrites it with what little the app could make of it.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

from common.log_utils import log_debug, log_error
from common.provenance import now_iso
from common.yaml_utils import YamlReadError, file_stamp, load_yaml, save_yaml, yaml_bases
from config import APP_VERSION, get_config

from backend.services.labels.label_summary_derivation import invalidate_labels_summary_cache
from backend.services.labels.label_types import Annotation, ImageLabels

if TYPE_CHECKING:
    from backend.dataset_loader import DatasetLoader

# Cache stamp of labels whose write failed: never equal to a file stamp, so the next
# load reads the file again (the disk version wins).
_UNSAVED = ("unsaved",)


class LabelFileError(Exception):
    """A label file exists but cannot be read; it is never overwritten."""

    def __init__(self, path: Path, cause: Exception) -> None:
        super().__init__(f"Cannot read label file {path}: {cause}")
        self.path = Path(path)
        self.cause = cause


def read_label_file(path: Path) -> Optional[ImageLabels]:
    """Parse a label file; None when it is absent or empty.

    The one rule for what makes a label file unreadable, shared by LabelStorage and the
    label summary derivation.

    A file holding a box with an unknown source (``auto`` included: suggestions are
    never label files) cannot be read.

    Raises:
        LabelFileError: the file exists but cannot be read or parsed.
    """
    try:
        data = load_yaml(path, strict=True)
        return ImageLabels.from_dict(data) if data else None
    except FileNotFoundError:
        return None
    except (YamlReadError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise LabelFileError(path, exc.cause if isinstance(exc, YamlReadError) else exc) from exc


class LabelStorage:
    """Reads and writes the label files of a single dataset, addressed by annotation id.

    Thread Safety: NOT thread-safe. Use from main thread only.
    """

    def __init__(
        self,
        dataset_path: Path,
        *,
        loader: Optional["DatasetLoader"] = None,
        schema_version: Optional[Callable[[], Optional[str]]] = None,
    ) -> None:
        """Initialize storage for a dataset.

        Args:
            dataset_path: Dataset root (holds ``labels/``).
            loader: Loader of the dataset, used to record the image each label file
                belongs to (``image_file``). Without it, ``image_file`` is not written.
            schema_version: Gives the ``schema_version`` of the label schema in use
                when a file is written (the header); without it, none is written.
        """
        self.dataset_path = Path(dataset_path)
        self._loader = loader
        self._schema_version = schema_version
        self._labels_dir = self.dataset_path / get_config().labels_dir
        # (channel, base) -> (file stamp when read or written, labels)
        self._cache: Dict[Tuple[str, str], Tuple[Any, ImageLabels]] = {}

    # =========================================================================
    # Reading
    # =========================================================================

    def label_path(self, channel: str, base: str) -> Path:
        """Path of the label file of an image (``labels/<channel>/<base>.yaml``)."""
        return self._labels_dir / channel / f"{base}.yaml"

    def bases(self, channel: str) -> List[str]:
        """Sorted bases of every label file of *channel* (hidden files skipped), whether or
        not the image is still active: trashing an image leaves its label files in place."""
        return yaml_bases(self._labels_dir / channel)

    def load(self, channel: str, base: str) -> ImageLabels:
        """Labels of an image (empty when it has no file).

        Read again whenever the file changed since the last read or write.

        Raises:
            LabelFileError: the file exists but cannot be read (logged; never cached).
        """
        key = (channel, base)
        path = self.label_path(channel, base)
        stamp = file_stamp(path)
        cached = self._cache.get(key)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        try:
            labels = read_label_file(path)
        except LabelFileError as error:
            log_error(str(error), "LABELS")
            raise
        if labels is None:
            labels = ImageLabels(image_file="", channel=channel)
        self._cache[key] = (stamp, labels)
        return labels

    # =========================================================================
    # Changes (each one is written at once)
    # =========================================================================

    def add(self, channel: str, base: str, ann: Annotation) -> int:
        """Add an annotation, write it and return its id."""
        labels = self.load(channel, base)
        ann_id = labels.add_annotation(ann)
        self.write(channel, base, labels)
        return ann_id

    def remove(self, channel: str, base: str, ann_id: int) -> Optional[Annotation]:
        """Remove an annotation by id; return it, or None when no annotation has the id."""
        labels = self.load(channel, base)
        ann = labels.get_annotation(ann_id)
        if ann is None:
            return None
        labels.remove_annotation(ann_id)
        self.write(channel, base, labels)
        return ann

    def clear(self, channel: str, base: str) -> int:
        """Remove every annotation of an image; return how many."""
        labels = self.load(channel, base)
        count = len(labels.annotations)
        labels.annotations.clear()
        if count:
            self.write(channel, base, labels)
        return count

    def write(self, channel: str, base: str, labels: ImageLabels) -> None:
        """Write *labels* to the image's label file, header included.

        The header gets this app version, the schema version in use and the time.
        The file is deleted when no annotation remains. The dataset's label summary
        cache is invalidated after every write.

        Raises:
            OSError: the file could not be written or deleted (the disk version is
                read again on the next load).
        """
        key = (channel, base)
        path = self.label_path(channel, base)
        labels.channel = channel
        labels.image_file = self._image_file(channel, base)
        try:
            if labels.annotations:
                labels.app_version = APP_VERSION
                labels.schema_version = self._schema_version() if self._schema_version else None
                labels.last_updated = now_iso()
                data = labels.to_dict()
                if not labels.image_file:
                    del data["image_file"]
                path.parent.mkdir(parents=True, exist_ok=True)
                if not save_yaml(path, data):
                    raise OSError(f"Cannot write label file {path}")
                log_debug(f"Saved {len(labels.annotations)} labels to {path}", "LABELS")
            elif path.exists():
                path.unlink()
                log_debug(f"Deleted labels file (no annotations left): {path}", "LABELS")
        except OSError:
            self._cache[key] = (_UNSAVED, labels)
            raise
        self._cache[key] = (file_stamp(path), labels)
        invalidate_labels_summary_cache(self.dataset_path)

    def _image_file(self, channel: str, base: str) -> str:
        """Image of the label file, relative to the dataset root; "" when the loader cannot tell."""
        if self._loader is None:
            return ""
        path = self._loader.get_image_path(base, channel)
        if path is None:
            return ""
        return path.relative_to(self._loader.root_dir).as_posix()

