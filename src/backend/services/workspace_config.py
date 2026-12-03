"""Workspace configuration service for persistent workspace-level settings.

Manages workspace-specific configuration stored in .workspace_config.yaml,
including default calibration paths and other workspace preferences.

Calibration paths are stored relative to the workspace root (absolute only when outside
it) and resolved against the root on load. Keys this module does not know are kept and
written back unchanged. A malformed file is reported as a problem and never overwritten:
the user fixes it by hand.

``load_workspace_config``, ``read_default_calibration`` and ``find_workspace_root`` read a
workspace's settings without the GUI's service, so CLIs, the export and the calibration
resolver read the same file the same way.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from common.log_utils import log_debug, log_info, log_warning
from common.ui_messages import calibration_source_name
from common.yaml_utils import YamlReadError, file_stamp, load_yaml, save_yaml
from config import get_config

_CONFIG = get_config()

# Keys of the calibration section and of the top level that the dataclasses own;
# every other key is kept in ``extra``.
_CALIBRATION_KEYS = ("intrinsic_path", "extrinsic_path", "source_dataset", "square_size_mm")
_TOP_LEVEL_KEYS = ("version", "calibration")


@dataclass
class CalibrationConfig:
    """Calibration configuration for workspace defaults."""

    intrinsic_path: Optional[Path] = None  # Absolute once loaded (stored relative to the workspace)
    extrinsic_path: Optional[Path] = None  # Absolute once loaded (stored relative to the workspace)
    source_dataset: Optional[str] = None   # Workspace-relative posix path of the source dataset (display)
    square_size_mm: Optional[float] = None # Chessboard square side length in mm
    extra: Dict[str, Any] = field(default_factory=dict)  # Unknown keys, written back unchanged

    def is_set(self) -> bool:
        """True when a default calibration file is configured (valid or not)."""
        return self.intrinsic_path is not None or self.extrinsic_path is not None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to YAML-compatible dict (paths as they are; the service relativizes them)."""
        d: Dict[str, Any] = {
            "intrinsic_path": str(self.intrinsic_path) if self.intrinsic_path else None,
            "extrinsic_path": str(self.extrinsic_path) if self.extrinsic_path else None,
            "source_dataset": self.source_dataset,
        }
        if self.square_size_mm is not None:
            d["square_size_mm"] = self.square_size_mm
        d.update(self.extra)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CalibrationConfig":
        """Deserialize from dict; raises ValueError for a value of the wrong type."""
        paths = {}
        for key in ("intrinsic_path", "extrinsic_path"):
            value = data.get(key)
            if value is not None and not isinstance(value, str):
                raise ValueError(f"calibration.{key} must be a path, not {value!r}")
            paths[key] = Path(value) if value else None
        source = data.get("source_dataset")
        if source is not None and not isinstance(source, str):
            raise ValueError(f"calibration.source_dataset must be text, not {source!r}")
        square_raw = data.get("square_size_mm")
        if square_raw is not None and (isinstance(square_raw, bool) or not isinstance(square_raw, (int, float))):
            raise ValueError(f"calibration.square_size_mm must be a number, not {square_raw!r}")
        return cls(
            intrinsic_path=paths["intrinsic_path"],
            extrinsic_path=paths["extrinsic_path"],
            source_dataset=source,
            square_size_mm=float(square_raw) if square_raw is not None else None,
            extra={key: value for key, value in data.items() if key not in _CALIBRATION_KEYS},
        )


@dataclass
class WorkspaceConfig:
    """Full workspace configuration."""

    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    version: int = 1
    extra: Dict[str, Any] = field(default_factory=dict)  # Unknown top-level keys, written back unchanged

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to YAML-compatible dict."""
        return {
            "version": self.version,
            "calibration": self.calibration.to_dict(),
            **self.extra,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WorkspaceConfig":
        """Deserialize from dict; raises ValueError for a section of the wrong type."""
        calib_data = data.get("calibration")
        if calib_data is None:
            calib_data = {}
        if not isinstance(calib_data, dict):
            raise ValueError(f"calibration must be a mapping, not {calib_data!r}")
        return cls(
            version=data.get("version", 1),
            calibration=CalibrationConfig.from_dict(calib_data),
            extra={key: value for key, value in data.items() if key not in _TOP_LEVEL_KEYS},
        )


def settings_path(workspace_root: Path) -> Path:
    """The workspace settings file of a workspace root."""
    return workspace_root / _CONFIG.workspace_settings_filename


def find_workspace_root(path: Path) -> Optional[Path]:
    """Return the nearest folder, ``path`` itself or an ancestor, holding the workspace settings file."""
    path = Path(path).resolve()
    for folder in (path, *path.parents):
        if settings_path(folder).is_file():
            return folder
    return None


def is_inside(root: Path, folder: Path) -> bool:
    """True when ``folder`` is ``root`` itself or lies below it (paths compared as given)."""
    return folder == root or root in folder.parents


def _resolve_calib_path(workspace_root: Path, p: Optional[Path]) -> Optional[Path]:
    """Resolve a stored calibration path (kept relative to the workspace root) to absolute."""
    if p is None:
        return None
    return p if p.is_absolute() else workspace_root / p


def relative_to_workspace(workspace_root: Optional[Path], p: Optional[Path]) -> Optional[str]:
    """``p`` as a posix path relative to the workspace root ('.' for the root itself).

    Kept relative so the setting survives the whole workspace being moved or remounted (an
    external drive whose mount point changes). A path outside the root stays absolute.
    """
    if p is None:
        return None
    p = Path(p)
    if workspace_root is not None and p.is_absolute():
        try:
            return p.relative_to(workspace_root).as_posix()
        except ValueError:
            pass
    return p.as_posix()


def load_workspace_config(workspace_root: Path) -> Tuple[Optional[WorkspaceConfig], Optional[str]]:
    """Read a workspace's settings file: (config, None), or (None, problem) when it is malformed.

    A missing file gives the defaults. Calibration paths come back absolute.
    """
    path = settings_path(workspace_root)
    try:
        data = load_yaml(path, strict=True)
    except FileNotFoundError:
        return WorkspaceConfig(), None
    except YamlReadError as exc:
        return None, f"The workspace settings file {path} cannot be read: {exc.cause}"
    try:
        config = WorkspaceConfig.from_dict(data)
    except ValueError as exc:
        return None, f"The workspace settings file {path} is malformed: {exc}"
    calib = config.calibration
    calib.intrinsic_path = _resolve_calib_path(workspace_root, calib.intrinsic_path)
    calib.extrinsic_path = _resolve_calib_path(workspace_root, calib.extrinsic_path)
    return config, None


def default_calibration_problem(calib: CalibrationConfig) -> Optional[str]:
    """Why a configured default calibration cannot be used, or None when it can."""
    paths = [p for p in (calib.intrinsic_path, calib.extrinsic_path) if p is not None]
    missing = [p for p in paths if not p.is_file()]
    if missing:
        name = calibration_source_name(calib.source_dataset)
        origin = f" (from '{name}')" if name else ""
        return (f"The workspace default calibration{origin} points to "
                f"missing files: {', '.join(str(p) for p in missing)}. "
                "Set the default again from a dataset that has calibration.")
    folders = sorted({str(p.parent) for p in paths})
    if len(folders) > 1:
        return (f"The workspace default calibration files are in two different folders ({' and '.join(folders)}). "
                "Set the default again from a dataset that has calibration.")
    return None


def _default_status(
    config: Optional[WorkspaceConfig], problem: Optional[str]
) -> Tuple[Optional[CalibrationConfig], Optional[str]]:
    """(default calibration or None, problem or None) of a loaded settings file."""
    if problem is not None or config is None:
        return None, problem
    calib = config.calibration
    if not calib.is_set():
        return None, None
    return calib, default_calibration_problem(calib)


def read_default_calibration(workspace_root: Path) -> Tuple[Optional[CalibrationConfig], Optional[str]]:
    """The default calibration of a workspace and its problem, read from disk (no service).

    (None, None): no default is set. (calib, problem): a default is set but broken.
    (None, problem): the settings file is malformed.
    """
    return _default_status(*load_workspace_config(workspace_root))


class WorkspaceConfigService:
    """Service for loading/saving workspace configuration.

    The file is read again whenever it changes on disk (an edit in the system editor), and
    a malformed file is never overwritten.
    """

    _instance: Optional["WorkspaceConfigService"] = None
    _workspace_path: Optional[Path] = None
    _config: Optional[WorkspaceConfig] = None
    _problem: Optional[str] = None
    _stamp: Optional[Tuple[int, int, int]] = None
    _loaded: bool = False

    def __new__(cls) -> "WorkspaceConfigService":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def set_workspace(self, workspace_path: Path) -> None:
        """Set the current workspace path and load its configuration."""
        if self._workspace_path == workspace_path:
            return
        self._workspace_path = workspace_path
        self._load()

    def _get_config_path(self) -> Optional[Path]:
        """Get the path to the workspace config file."""
        if not self._workspace_path:
            return None
        return settings_path(self._workspace_path)

    def _load(self) -> None:
        """Load configuration from disk."""
        self._loaded = True
        config_path = self._get_config_path()
        if not config_path:
            self._config, self._problem, self._stamp = WorkspaceConfig(), None, None
            return
        self._stamp = file_stamp(config_path)
        self._config, self._problem = load_workspace_config(self._workspace_path)
        if self._problem:
            log_warning(self._problem, "WORKSPACE_CFG")
        elif self._stamp is None:
            log_debug(f"No workspace config found at {config_path}, using defaults", "WORKSPACE_CFG")
        else:
            log_info(f"Loaded workspace config from {config_path.name}", "WORKSPACE_CFG")

    def _refresh(self) -> None:
        """Load the file if it was never read or changed on disk since it was read."""
        config_path = self._get_config_path()
        if not self._loaded or (config_path and file_stamp(config_path) != self._stamp):
            self._load()

    def save(self) -> bool:
        """Save configuration to disk; refuses while the file on disk is malformed."""
        config_path = self._get_config_path()
        if not config_path or not self._config:
            if self._problem:
                log_warning(f"Not saving the workspace config: {self._problem}", "WORKSPACE_CFG")
            return False

        data = self._config.to_dict()
        calib = data["calibration"]
        calib["intrinsic_path"] = relative_to_workspace(self._workspace_path, self._config.calibration.intrinsic_path)
        calib["extrinsic_path"] = relative_to_workspace(self._workspace_path, self._config.calibration.extrinsic_path)
        if not save_yaml(config_path, data, sort_keys=False):
            return False
        self._stamp = file_stamp(config_path)
        log_info(f"Saved workspace config to {config_path.name}", "WORKSPACE_CFG")
        return True

    @property
    def config(self) -> WorkspaceConfig:
        """Get the current workspace configuration (the defaults while the file is malformed)."""
        self._refresh()
        return self._config or WorkspaceConfig()

    def set_default_calibration(
        self,
        intrinsic_path: Optional[Path] = None,
        extrinsic_path: Optional[Path] = None,
        source_dataset: Optional[Path] = None,
    ) -> bool:
        """Set the default calibration for the workspace.

        The square size and any other setting are kept.

        Args:
            intrinsic_path: Path to intrinsic calibration YAML
            extrinsic_path: Path to extrinsic calibration YAML (same folder as the intrinsic)
            source_dataset: Folder of the dataset the calibration came from, absolute or
                relative to the workspace root; stored relative to the root.

        Returns:
            True if saved successfully

        Raises:
            ValueError: no file is given, or the two files are in different folders.
        """
        paths = [Path(p) for p in (intrinsic_path, extrinsic_path) if p is not None]
        if not paths:
            raise ValueError("set_default_calibration() needs at least one calibration file")
        if len({p.parent for p in paths}) > 1:
            raise ValueError(f"Default calibration files must be in one folder: {intrinsic_path}, {extrinsic_path}")
        self._refresh()
        if self._config is None:
            log_warning(f"Not saving the workspace config: {self._problem}", "WORKSPACE_CFG")
            return False
        self._config.calibration = replace(
            self._config.calibration,
            intrinsic_path=Path(intrinsic_path) if intrinsic_path is not None else None,
            extrinsic_path=Path(extrinsic_path) if extrinsic_path is not None else None,
            source_dataset=relative_to_workspace(self._workspace_path, source_dataset),
        )
        return self.save()

    def clear_default_calibration(self) -> bool:
        """Clear the default calibration for the workspace (the square size and other settings stay)."""
        self._refresh()
        if self._config is None:
            log_warning(f"Not saving the workspace config: {self._problem}", "WORKSPACE_CFG")
            return False
        self._config.calibration = replace(
            self._config.calibration, intrinsic_path=None, extrinsic_path=None, source_dataset=None,
        )
        return self.save()

    def default_calibration_status(self) -> Tuple[Optional[CalibrationConfig], Optional[str]]:
        """(default calibration or None, problem or None), like read_default_calibration.

        A broken default comes back with its problem, so it can be shown and cleared.
        """
        self._refresh()
        return _default_status(self._config, self._problem)


def get_workspace_config_service() -> WorkspaceConfigService:
    """Get the global workspace config service instance."""
    return WorkspaceConfigService()
