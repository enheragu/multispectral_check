"""Which calibration a dataset uses: the only code that decides it, and the only parser of its files.

A dataset takes its calibration as a whole from ONE level, never mixed:

1. ``OWN``: calibration files in the dataset folder itself.
2. ``COLLECTION``: files in the nearest ancestor folder that has any. A collection solves its
   calibration at its root (every ancestor of a dataset is a collection,
   ``dataset_layout.is_collection_dir``), so its children use it.
3. ``WORKSPACE_DEFAULT``: the default set in the workspace settings file.

The workspace root bounds the walk: within a workspace only ancestors strictly below its root
count, and files at or above it are never used. A dataset in no known workspace (a folder
opened from the recents, outside the GUI's workspace and below no settings file) has nothing
to bound it, so every ancestor counts: a loose calibration collection's children still use
its files, whoever resolves them.

The first level with ANY calibration file is the source: both files come from that level and
a missing one is None. A broken level gives that source with a ``problem`` and no files, and
the search never falls through to the next level. Broken means: a file that cannot be read or
parsed, an intrinsic file without valid channels, an extrinsic file without rotation and
translation, a camera matrix, distortion, rotation or translation with a value that is not a
finite number, a default whose files are missing or in two folders, or a malformed settings file.

An extrinsic file records the intrinsic file it was solved with (``intrinsic_ref``, written by
the extrinsic solver); ``extrinsic_stale`` says whether the resolved intrinsic is another one
(None when the extrinsic file predates intrinsic_ref).

The workspace root is the caller's, else the nearest folder holding the workspace settings file,
and the resolution keeps it (``workspace_root``) for everything that follows from it: the
GUI session passes the GUI's workspace and the export its workspace, the report shows the
session's resolution and the stereo export checks a collection's children against the same
root, so they all resolve the same way. ``IMPORTED`` (a complete calibration imported from
one file in the GUI, ``load_imported_calibration``) is applied only by the session. Nothing
here writes.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from backend.dataset_layout import CHANNEL_DIR_NAMES
from backend.services.workspace_config import (find_workspace_root, is_inside, load_workspace_config,
                                               read_default_calibration, relative_to_workspace)
from common.provenance import parse_iso
from common.yaml_utils import YamlReadError, load_yaml
from config import get_config

_CONFIG = get_config()

# The section of an intrinsic file (and of an imported calibration file) that holds each
# channel's intrinsics, and the section of an imported calibration file that holds its extrinsic.
INTRINSIC_CHANNELS_KEY = "channels"
IMPORT_EXTRINSIC_KEY = "extrinsic"

# Units a calibration file may give its square size in, as millimetres per unit.
_MM_PER_UNIT = {"mm": 1.0, "cm": 10.0, "m": 1000.0}

# Where effective_square_size_mm took the square size from.
SQUARE_SIZE_FROM_FILE = "calibration_file"
SQUARE_SIZE_FROM_WORKSPACE = "workspace_config"
SQUARE_SIZE_FROM_APP = "app_default"


class CalibrationSource(str, Enum):
    """Where a dataset's calibration comes from."""

    OWN = "own"
    COLLECTION = "collection"
    WORKSPACE_DEFAULT = "workspace_default"
    IMPORTED = "imported"  # imported from one file in the GUI: session only, never resolved here
    NONE = "none"


class CalibrationReadError(Exception):
    """A calibration file cannot be read, or its content is not a valid calibration."""


@dataclass(frozen=True)
class CalibrationFileRef:
    """One calibration file a resolution uses: its path, when it was solved and its content hash."""

    path: Path
    solved_at: Optional[datetime]  # parse_iso(updated_at); None when absent or unparseable
    solved_at_raw: Optional[str]   # updated_at as written in the file
    sha256: str                    # of the file bytes

    def record(self) -> Dict[str, Any]:
        """``{file, solved_at, sha256}``: the file name, the aware ISO time (or None) and the hash."""
        return {
            "file": self.path.name,
            "solved_at": self.solved_at.isoformat() if self.solved_at else None,
            "sha256": self.sha256,
        }


@dataclass(frozen=True)
class CalibrationResolution:
    """The calibration a dataset uses: one source level, its files, or the problem that breaks it."""

    dataset_dir: Path
    source: CalibrationSource
    source_dir: Optional[Path] = None      # folder holding the files (None for NONE)
    source_dataset: Optional[str] = None   # source_dir relative to the workspace root, posix
    intrinsic: Optional[CalibrationFileRef] = None
    extrinsic: Optional[CalibrationFileRef] = None
    problem: Optional[str] = None
    extrinsic_stale: Optional[bool] = None  # extrinsic solved with other intrinsics; None: unknown
    workspace_root: Optional[Path] = None   # the root it was resolved against; None: no known workspace

    @property
    def inherited(self) -> bool:
        """True when the calibration comes from a collection or the workspace default."""
        return self.source in (CalibrationSource.COLLECTION, CalibrationSource.WORKSPACE_DEFAULT)

    @property
    def broken(self) -> bool:
        """True when the source level cannot be used (see ``problem``)."""
        return self.problem is not None

    def record(self) -> Dict[str, Any]:
        """YAML-safe record of this resolution (the calibration the dataset uses), for exports
        and derived outputs. An export that leaves it out says why next to it
        (``calibration_not_applied`` in .export_info.yaml).

        Keys: ``source`` (CalibrationSource value), ``source_dataset``, ``intrinsic`` and
        ``extrinsic`` (CalibrationFileRef.record() or None), ``extrinsic_stale`` and ``problem``.
        """
        return {
            "source": self.source.value,
            "source_dataset": self.source_dataset,
            "intrinsic": self.intrinsic.record() if self.intrinsic else None,
            "extrinsic": self.extrinsic.record() if self.extrinsic else None,
            "extrinsic_stale": self.extrinsic_stale,
            "problem": self.problem,
        }


@dataclass(frozen=True)
class LoadedCalibration:
    """The content of a resolution's files."""

    resolution: CalibrationResolution
    matrices: Dict[str, Dict[str, Any]]     # channel -> its intrinsic section, as in the file
    extrinsic: Optional[Dict[str, Any]]     # the extrinsic file's mapping
    pattern_size: Optional[Tuple[int, int]]
    square_size: Optional[Tuple[float, str]]  # (value, unit) as written in the intrinsic file
    image_size: Dict[str, Tuple[int, int]]  # channel -> (width, height) the intrinsics were solved for
    file_metadata: Dict[str, Any]           # intrinsic file's top-level keys other than channels


@dataclass(frozen=True)
class _Intrinsic:
    matrices: Dict[str, Dict[str, Any]]
    pattern_size: Optional[Tuple[int, int]]
    square_size: Optional[Tuple[float, str]]
    image_size: Dict[str, Tuple[int, int]]
    metadata: Dict[str, Any]


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _numeric_array(value: Any) -> Optional[np.ndarray]:
    """A nested list of numbers as an array, or None when it is not one."""
    if not isinstance(value, list):
        return None
    try:
        return np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None


def _numeric_shape(value: Any) -> Optional[Tuple[int, ...]]:
    """Shape of a nested list of numbers, or None when it is not one."""
    array = _numeric_array(value)
    return array.shape if array is not None else None


def _check_finite(value: Any, path: Path, what: str) -> None:
    """Raise CalibrationReadError when the (shape-checked) numbers of ``what`` are not all finite."""
    if not np.isfinite(_numeric_array(value)).all():  # type: ignore[arg-type]
        raise CalibrationReadError(f"{path}: {what} has values that are not finite numbers")


def _size_pair(value: Any) -> Optional[Tuple[int, int]]:
    """``[a, b]`` of two positive integers as a tuple, or None."""
    if (isinstance(value, list) and len(value) == 2
            and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in value)):
        return value[0], value[1]
    return None


def _read_file(path: Path) -> Tuple[Dict[str, Any], str]:
    """The parsed mapping of a calibration file and the sha256 of its bytes."""
    try:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        data = load_yaml(path, strict=True)
    except (OSError, YamlReadError) as exc:
        raise CalibrationReadError(f"Cannot read {path}: {exc}") from exc
    return data, digest


def _parse_intrinsic(data: Dict[str, Any], path: Path) -> _Intrinsic:
    """The content of an intrinsic file's mapping; raises CalibrationReadError when it is not valid."""
    channels = data.get(INTRINSIC_CHANNELS_KEY)
    if not isinstance(channels, dict) or not channels:
        raise CalibrationReadError(f"{path} has no calibrated channels")
    matrices: Dict[str, Dict[str, Any]] = {}
    image_size: Dict[str, Tuple[int, int]] = {}
    for channel, section in channels.items():
        if not isinstance(section, dict):
            raise CalibrationReadError(f"{path}: channel '{channel}' is not a mapping")
        if _numeric_shape(section.get("camera_matrix")) != (3, 3):
            raise CalibrationReadError(f"{path}: channel '{channel}' has no 3x3 camera_matrix")
        shape = _numeric_shape(section.get("distortion"))
        if shape is None or len(shape) != 1 or not shape[0]:
            raise CalibrationReadError(f"{path}: channel '{channel}' has no distortion coefficients")
        for key in ("camera_matrix", "distortion"):
            _check_finite(section[key], path, f"channel '{channel}' {key}")
        size = _size_pair(section.get("image_size"))
        if size is None:
            raise CalibrationReadError(f"{path}: channel '{channel}' has no image_size [width, height]")
        matrices[str(channel)] = section
        image_size[str(channel)] = size

    pattern_size = None
    if "pattern_size" in data:
        pattern_size = _size_pair(data["pattern_size"])
        if pattern_size is None:
            raise CalibrationReadError(f"{path}: pattern_size is not [columns, rows]: {data['pattern_size']!r}")

    square_size = None
    if "square_size" in data:
        raw = data["square_size"]
        if (not isinstance(raw, dict) or not _is_number(raw.get("value")) or raw["value"] <= 0
                or raw.get("unit") not in _MM_PER_UNIT):
            raise CalibrationReadError(
                f"{path}: square_size must be {{value: <positive number>, unit: "
                f"{' | '.join(_MM_PER_UNIT)}}}, not {raw!r}")
        square_size = (float(raw["value"]), raw["unit"])

    metadata = {key: value for key, value in data.items() if key != INTRINSIC_CHANNELS_KEY}
    return _Intrinsic(matrices, pattern_size, square_size, image_size, metadata)


def _parse_extrinsic(data: Any, path: Path) -> Dict[str, Any]:
    """An extrinsic file's mapping, checked; raises CalibrationReadError when it is not valid."""
    if not isinstance(data, dict):
        raise CalibrationReadError(f"{path}: the extrinsic is not a mapping")
    if _numeric_shape(data.get("rotation")) != (3, 3):
        raise CalibrationReadError(f"{path} has no 3x3 rotation")
    shape = _numeric_shape(data.get("translation"))
    if shape is None or int(np.prod(shape)) != 3:
        raise CalibrationReadError(f"{path} has no 3-element translation")
    for key in ("rotation", "translation"):
        _check_finite(data[key], path, key)
    return data


def _file_ref(path: Path, data: Dict[str, Any], digest: str) -> CalibrationFileRef:
    raw = data.get("updated_at")
    raw_text = str(raw) if raw is not None else None
    return CalibrationFileRef(path=path, solved_at=parse_iso(raw_text), solved_at_raw=raw_text, sha256=digest)


def _calibration_files(folder: Path) -> Tuple[Path, Path]:
    return folder / _CONFIG.calibration_intrinsic_filename, folder / _CONFIG.calibration_extrinsic_filename


def _resolve_level(
    dataset_dir: Path,
    workspace_root: Optional[Path],
    source: CalibrationSource,
    source_dir: Path,
    source_dataset: Optional[str],
    intrinsic_path: Optional[Path],
    extrinsic_path: Optional[Path],
) -> CalibrationResolution:
    """The resolution of a level whose files are known: each one read and checked, or the problem."""
    refs: List[Optional[CalibrationFileRef]] = []
    extrinsic_data: Optional[Dict[str, Any]] = None
    try:
        for path, parse in ((intrinsic_path, _parse_intrinsic), (extrinsic_path, _parse_extrinsic)):
            if path is None:
                refs.append(None)
                continue
            data, digest = _read_file(path)
            parse(data, path)
            refs.append(_file_ref(path, data, digest))
            if parse is _parse_extrinsic:
                extrinsic_data = data
    except CalibrationReadError as exc:
        return CalibrationResolution(dataset_dir, source, source_dir, source_dataset, problem=str(exc),
                                     workspace_root=workspace_root)
    return CalibrationResolution(dataset_dir, source, source_dir, source_dataset,
                                 intrinsic=refs[0], extrinsic=refs[1],
                                 extrinsic_stale=_extrinsic_stale(refs[0], extrinsic_data),
                                 workspace_root=workspace_root)


def _extrinsic_stale(intrinsic: Optional[CalibrationFileRef], extrinsic: Optional[Dict[str, Any]]) -> Optional[bool]:
    """Whether the extrinsic was solved with other intrinsics than the resolved ones.

    The extrinsic solver records ``intrinsic_ref.sha256``, the hash of the intrinsic file it
    used. None (unknown) without an extrinsic, without a resolved intrinsic, or for an extrinsic
    file written before intrinsic_ref existed.
    """
    if intrinsic is None or extrinsic is None:
        return None
    ref = extrinsic.get("intrinsic_ref")
    if not isinstance(ref, dict) or not isinstance(ref.get("sha256"), str):
        return None
    return ref["sha256"] != intrinsic.sha256


def _existing_files(folder: Path) -> Optional[Tuple[Optional[Path], Optional[Path]]]:
    """(intrinsic, extrinsic) of a folder with a missing one as None; None when it has neither."""
    files = tuple(path if path.is_file() else None for path in _calibration_files(folder))
    return files if any(files) else None


def _ancestors_below(dataset_dir: Path, workspace_root: Optional[Path]) -> List[Path]:
    """Ancestors of dataset_dir, nearest first, strictly below the workspace root (all without one)."""
    if workspace_root is None:
        return list(dataset_dir.parents)
    return [p for p in dataset_dir.parents if p != workspace_root and is_inside(workspace_root, p)]


def resolve_calibration(dataset_dir: Path, workspace_root: Optional[Path] = None) -> CalibrationResolution:
    """Decide which calibration ``dataset_dir`` uses (see the module docstring). Reads, never writes.

    ``workspace_root`` defaults to find_workspace_root(dataset_dir); without either, every
    ancestor counts. Raises ValueError when a given workspace root does not contain dataset_dir.
    """
    dataset_dir = Path(dataset_dir).resolve()
    if workspace_root is None:
        workspace_root = find_workspace_root(dataset_dir)
    else:
        workspace_root = Path(workspace_root).resolve()
        if not is_inside(workspace_root, dataset_dir):
            raise ValueError(f"{dataset_dir} is not inside the workspace {workspace_root}")

    levels = [(CalibrationSource.OWN, dataset_dir)]
    levels += [(CalibrationSource.COLLECTION, folder) for folder in _ancestors_below(dataset_dir, workspace_root)]
    for source, folder in levels:
        files = _existing_files(folder)
        if files is not None:
            return _resolve_level(dataset_dir, workspace_root, source, folder,
                                  relative_to_workspace(workspace_root, folder), *files)

    if workspace_root is None:
        return CalibrationResolution(dataset_dir, CalibrationSource.NONE)
    calib, problem = read_default_calibration(workspace_root)
    if calib is None and problem is None:
        return CalibrationResolution(dataset_dir, CalibrationSource.NONE, workspace_root=workspace_root)
    default_dir = None
    if calib is not None:
        default_dir = (calib.intrinsic_path or calib.extrinsic_path).parent
    source_dataset = relative_to_workspace(workspace_root, default_dir)
    if problem is not None:
        return CalibrationResolution(dataset_dir, CalibrationSource.WORKSPACE_DEFAULT, default_dir,
                                     source_dataset, problem=problem, workspace_root=workspace_root)
    return _resolve_level(dataset_dir, workspace_root, CalibrationSource.WORKSPACE_DEFAULT, default_dir,
                          source_dataset, calib.intrinsic_path, calib.extrinsic_path)


def _loaded(resolution: CalibrationResolution, intrinsic: Optional[_Intrinsic],
            extrinsic: Optional[Dict[str, Any]]) -> LoadedCalibration:
    return LoadedCalibration(
        resolution=resolution,
        matrices=intrinsic.matrices if intrinsic else {},
        extrinsic=extrinsic,
        pattern_size=intrinsic.pattern_size if intrinsic else None,
        square_size=intrinsic.square_size if intrinsic else None,
        image_size=intrinsic.image_size if intrinsic else {},
        file_metadata=intrinsic.metadata if intrinsic else {},
    )


def load_calibration(resolution: CalibrationResolution) -> LoadedCalibration:
    """Read the files of a resolution. NONE gives an empty calibration.

    Raises CalibrationReadError for a broken resolution, or when a file no longer reads or
    changed since it was resolved (resolve again).
    """
    if resolution.broken:
        raise CalibrationReadError(resolution.problem)
    intrinsic: Optional[_Intrinsic] = None
    extrinsic: Optional[Dict[str, Any]] = None
    if resolution.intrinsic is not None:
        data = _read_checked(resolution.intrinsic)
        intrinsic = _parse_intrinsic(data, resolution.intrinsic.path)
    if resolution.extrinsic is not None:
        data = _read_checked(resolution.extrinsic)
        extrinsic = _parse_extrinsic(data, resolution.extrinsic.path)
    return _loaded(resolution, intrinsic, extrinsic)


def _read_checked(ref: CalibrationFileRef) -> Dict[str, Any]:
    data, digest = _read_file(ref.path)
    if digest != ref.sha256:
        raise CalibrationReadError(f"{ref.path} changed since its calibration was resolved")
    return data


def load_imported_calibration(path: Path, dataset_dir: Path,
                              workspace_root: Optional[Path]) -> LoadedCalibration:
    """A complete calibration read from one file, for DatasetSession.import_calibration (IMPORTED).

    The file holds an intrinsic file's content (``channels`` with every channel, and optionally
    pattern_size, square_size and updated_at) and an extrinsic file's content under
    ``extrinsic``, each checked as in those files. An import replaces the whole calibration and
    never mixes with another source, so a file without every channel's intrinsics or without the
    extrinsic is refused: CalibrationReadError names what is missing (or why it is not valid).
    """
    path = Path(path).resolve()
    data, digest = _read_file(path)
    channels = data.get(INTRINSIC_CHANNELS_KEY)
    present = channels if isinstance(channels, dict) else {}
    missing = [f"the {channel} intrinsics" for channel in CHANNEL_DIR_NAMES if channel not in present]
    if data.get(IMPORT_EXTRINSIC_KEY) is None:
        missing.append(f"the extrinsic ('{IMPORT_EXTRINSIC_KEY}' section)")
    if missing:
        raise CalibrationReadError(f"{path} does not hold a complete calibration: it lacks {', '.join(missing)}")
    intrinsic = _parse_intrinsic({key: value for key, value in data.items() if key != IMPORT_EXTRINSIC_KEY}, path)
    extrinsic = _parse_extrinsic(data[IMPORT_EXTRINSIC_KEY], path)
    resolution = CalibrationResolution(
        dataset_dir=Path(dataset_dir).resolve(),
        source=CalibrationSource.IMPORTED,
        source_dir=path.parent,
        source_dataset=path.as_posix(),
        intrinsic=_file_ref(path, data, digest),
        extrinsic=_file_ref(path, extrinsic, digest),
        workspace_root=workspace_root,
    )
    return _loaded(resolution, intrinsic, extrinsic)


def effective_square_size_mm(loaded: LoadedCalibration) -> Tuple[Optional[float], Optional[str]]:
    """The chessboard square side in mm and where it came from (a SQUARE_SIZE_FROM_* value).

    The intrinsic file (the value it was solved with, in its unit) comes first, then the
    settings of the workspace it was resolved in, then the app default; (None, None) when none
    is set. Raises CalibrationReadError when the workspace settings are needed but malformed.
    """
    if loaded.square_size is not None:
        value, unit = loaded.square_size
        return value * _MM_PER_UNIT[unit], SQUARE_SIZE_FROM_FILE
    return _configured_square_size_mm(loaded.resolution.workspace_root)


class SolveSquareSize(NamedTuple):
    """The square size a solve records by default (square_size_for_solve)."""

    size: Optional[Tuple[float, str]]  # (value, unit) as it would be written; None when none is set
    origin: Optional[str]              # where it came from: a SQUARE_SIZE_FROM_* value

    @property
    def mm(self) -> Optional[float]:
        return self.size[0] * _MM_PER_UNIT[self.size[1]] if self.size is not None else None


def square_size_for_solve(folder: Path, workspace_root: Optional[Path] = None) -> SolveSquareSize:
    """The square size (value, unit) a calibration solved in ``folder`` records in its file
    unless the person gives another when starting it (calibration_store.save_intrinsic_solve).

    It is the effective square size of the calibration ``folder`` uses before the solve
    (effective_square_size_mm: the file's own, as written, else the workspace's, else the app
    default), so a solve keeps the size the chain gives instead of the app default. A broken
    source level skips to the workspace's. Raises CalibrationReadError when the workspace
    settings are needed but malformed.
    """
    resolution = resolve_calibration(folder, workspace_root)
    loaded = _loaded(resolution, None, None)
    if not resolution.broken:
        try:
            loaded = load_calibration(resolution)
        except CalibrationReadError:
            pass  # changed or unreadable since it was resolved: as a broken level
    if loaded.square_size is not None:
        return SolveSquareSize(loaded.square_size, SQUARE_SIZE_FROM_FILE)
    value, origin = effective_square_size_mm(loaded)
    return SolveSquareSize((value, "mm"), origin) if value is not None else SolveSquareSize(None, None)


def _configured_square_size_mm(workspace_root: Optional[Path]) -> Tuple[Optional[float], Optional[str]]:
    """The square side the settings give when no calibration file does: the workspace's, else
    the app default; (None, None) when neither is set."""
    if workspace_root is not None:
        settings, problem = load_workspace_config(workspace_root)
        if problem is not None:
            raise CalibrationReadError(problem)
        if settings.calibration.square_size_mm:
            return settings.calibration.square_size_mm, SQUARE_SIZE_FROM_WORKSPACE
    if _CONFIG.chessboard_square_size_mm > 0:
        return float(_CONFIG.chessboard_square_size_mm), SQUARE_SIZE_FROM_APP
    return None, None
