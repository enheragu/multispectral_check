"""Utilities for YAML serialization with compact, human-readable output.

This module provides functions to read and write YAML files with smart formatting:
- Dictionaries containing only basic types are written in flow style: {key: value}
- Lists of basic types are written in flow style: [a, b, c]
- Complex nested structures use block style for readability
"""
from __future__ import annotations

import errno
import os
import shutil
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import yaml

from common.log_utils import log_debug, log_warning
from common.provenance import now_iso
from config import APP_NAME, APP_VERSION, REPO_URL

# Prefer the C-extension SafeLoader when available (much faster parsing).
_SafeLoader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_BaseLoader = getattr(yaml, "CBaseLoader", yaml.BaseLoader)

# chmod errors of filesystems without POSIX permissions (FUSE mounts, NTFS). The
# temp file then keeps the filesystem's default mode, which is all it can store.
_CHMOD_UNSUPPORTED_ERRNOS = frozenset({errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP})


class YamlReadError(Exception):
    """A YAML file exists but cannot be read or parsed (``load_yaml(strict=True)``)."""

    def __init__(self, path: Union[str, Path], cause: Exception) -> None:
        super().__init__(f"Cannot read YAML {path}: {cause}")
        self.path = Path(path)
        self.cause = cause


def get_metadata_fields() -> Dict[str, Any]:
    """Generate metadata fields for YAML persistence: timestamp, app version, and origin.

    Returns:
        Dict with last_updated (tz-aware ISO 8601 time, provenance.now_iso), app_version,
        and generated_by fields.
    """
    return {
        "last_updated": now_iso(),
        "app_version": APP_VERSION,
        "generated_by": f"{APP_NAME} {REPO_URL}",
    }


def without_metadata(
    data: Dict[str, Any], section: Optional[str] = None, *, keys: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """``data`` without its write stamp: its content, to compare before a rewrite.

    The stamp is the get_metadata_fields keys, or *keys* for a file stamped otherwise (the
    stereo alignment export's provenance stamp). They are removed from the top level, or
    from ``data[section]`` for a file that keeps them in a section (the summary's
    dataset_info). Files are rewritten only when this content changed, so an unchanged file
    keeps its timestamp. ``data`` itself is not modified.
    """
    stamp_keys = frozenset(get_metadata_fields() if keys is None else keys)
    if section is None:
        return {key: value for key, value in data.items() if key not in stamp_keys}
    content = dict(data)
    if isinstance(content.get(section), dict):
        content[section] = without_metadata(content[section], keys=stamp_keys)
    return content


def _is_basic_types(values: Any) -> bool:
    """Check if all values are of basic serializable types."""
    basic_types = (int, str, bool, float, type(None))
    if isinstance(values, dict):
        return all(isinstance(v, basic_types) for v in values.values())
    if isinstance(values, (list, tuple)):
        return all(isinstance(v, basic_types) for v in values)
    return isinstance(values, basic_types)


def _is_compact_dict(data: dict) -> bool:
    """Check if a dict should be written in flow style (one line)."""
    if not data:
        return True
    # Flow style for dicts with only basic values and not too many items
    if len(data) > 6:
        return False
    return _is_basic_types(data)


def _is_compact_list(data: list) -> bool:
    """Check if a list should be written in flow style (one line)."""
    if not data:
        return True
    # Flow style for short lists of basic types
    if len(data) > 20:
        return False
    return _is_basic_types(data)


class CompactDumper(yaml.SafeDumper):
    """Custom YAML dumper that uses flow style for simple structures."""

    pass


def _represent_dict(dumper: CompactDumper, data: dict) -> yaml.Node:
    """Represent dict with flow style for simple dicts."""
    if _is_compact_dict(data):
        return dumper.represent_mapping("tag:yaml.org,2002:map", data, flow_style=True)
    return dumper.represent_mapping("tag:yaml.org,2002:map", data, flow_style=False)


def _represent_list(dumper: CompactDumper, data: list) -> yaml.Node:
    """Represent list with flow style for simple lists."""
    if _is_compact_list(data):
        return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=True)
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=False)


# Register custom representers
CompactDumper.add_representer(dict, _represent_dict)
CompactDumper.add_representer(list, _represent_list)


def load_yaml(file_path: Union[str, Path], *, raw: bool = False, strict: bool = False) -> dict:
    """Load a YAML file and return its contents as a dict.

    Args:
        file_path: Path to the YAML file.
        raw: Keep every scalar as the string written in the file, with no int, float or
            date resolution (YAML 1.1 would read ``000730`` as the octal number 472).
        strict: Raise instead of returning an empty dict, so callers can tell an
            absent file from an unreadable one.

    Returns:
        Parsed YAML content as dict (empty for an empty file). Without ``strict``,
        returns empty dict on error.

    Raises:
        FileNotFoundError: ``strict`` and the file does not exist.
        YamlReadError: ``strict`` and the file cannot be read, is malformed YAML or
            its top level is not a mapping.
    """
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            result = yaml.load(f, Loader=_BaseLoader if raw else _SafeLoader)
    except FileNotFoundError:
        if strict:
            raise
        return {}
    except (OSError, yaml.YAMLError) as exc:
        if strict:
            raise YamlReadError(file_path, exc) from exc
        return {}
    if isinstance(result, dict):
        return result
    if strict and result is not None:
        raise YamlReadError(file_path, ValueError(f"top level is a {type(result).__name__}, not a mapping"))
    return {}


# One lock per file (resolved path), shared by every reader and writer of the process.
# Entries are never removed: a lock is a few bytes and a dataset has a bounded number of files.
_FILE_LOCKS: Dict[Path, threading.RLock] = {}
_FILE_LOCKS_GUARD = threading.Lock()


def file_lock(path: Union[str, Path]) -> threading.RLock:
    """The process-wide lock of the file at *path* (reentrant). Whoever reads, changes and
    writes a file that several threads write (a suggestion file, a run registry, a label
    file) holds it throughout, so no change made in between is lost."""
    key = Path(path).resolve()
    with _FILE_LOCKS_GUARD:
        lock = _FILE_LOCKS.get(key)
        if lock is None:
            lock = _FILE_LOCKS[key] = threading.RLock()
        return lock


def file_stamp(file_path: Union[str, Path]) -> Optional[Tuple[int, int, int]]:
    """Return ``(st_ino, st_mtime_ns, st_size)`` of a file, or None when it does not exist.

    Tells whether a file changed since it was read. The inode is part of it because
    ``save_yaml`` replaces the file: every save creates a new inode, so two saves within
    the filesystem's timestamp resolution still give different stamps.
    """
    try:
        st = os.stat(file_path)
    except (FileNotFoundError, NotADirectoryError):
        return None
    return (st.st_ino, st.st_mtime_ns, st.st_size)


def yaml_bases(folder: Union[str, Path]) -> List[str]:
    """Sorted bases of the ``*.yaml`` files under *folder*, nested folders included: each
    file's path relative to *folder*, without the suffix, in posix form (``sub/0001``).

    A file or folder whose name starts with a dot is skipped (temp files, conflict copies).
    A missing folder gives an empty list.
    """
    folder = Path(folder)
    if not folder.is_dir():
        return []
    bases = []
    for path in folder.rglob("*.yaml"):
        relative = path.relative_to(folder)
        if any(part.startswith(".") for part in relative.parts):
            continue
        bases.append(relative.with_suffix("").as_posix())
    return sorted(bases)


def save_yaml(file_path: Union[str, Path], data: Any, *, sort_keys: bool = False) -> bool:
    """Save data to a YAML file with compact formatting, atomically.

    The content goes to a hidden ``.tmp`` file in the target's folder, which is fsynced
    and then renamed onto the target, so readers never see a partial file and a crash
    or a full disk leaves the previous version intact. The ``.tmp`` suffix keeps the
    temp file out of every ``*.yaml`` glob.

    Args:
        file_path: Path to write the YAML file. A symlink is followed: its target is replaced.
        data: Data structure to serialize.
        sort_keys: Whether to sort dictionary keys.

    Returns:
        True if successful, False on error.
    """
    try:
        # Serialize to string first so a failed serialization never creates the temp file.
        content = yaml.dump(
            data,
            Dumper=CompactDumper,
            default_flow_style=False,
            sort_keys=sort_keys,
            allow_unicode=True,
            width=5000,  # Prevent line wrapping in flow style
        )
    except yaml.YAMLError as exc:
        log_warning(f"Failed to write YAML to {file_path}: {exc}", "YAML")
        return False
    return _write_text_atomically(file_path, content)


def copy_yaml(source: Union[str, Path], file_path: Union[str, Path]) -> bool:
    """Copy a YAML file as it is (comments and layout kept), atomically as save_yaml writes.

    For a file a person wrote and keeps editing (a label schema): its text is copied, not
    parsed and dumped again. Returns True if it was copied; False when the source cannot be
    read or the target cannot be written (logged), the target then left as it was.
    """
    try:
        content = Path(source).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        log_warning(f"Failed to read {source} to copy it to {file_path}: {exc}", "YAML")
        return False
    return _write_text_atomically(file_path, content)


def _write_text_atomically(file_path: Union[str, Path], content: str) -> bool:
    """The one write of save_yaml and copy_yaml (see save_yaml): a hidden temp file in the
    target's folder, fsynced, then renamed onto the target. False on error (logged)."""
    target = Path(file_path).resolve()
    # pid + thread id: concurrent writers of the same file never share a temp file.
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        # Plain open(): the mode follows the umask like a direct write, whereas
        # tempfile creates 0600 files that other users of a shared drive cannot read.
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        if target.exists():
            _copy_mode(target, tmp_path)
        os.replace(tmp_path, target)
        return True
    except OSError as exc:
        tmp_path.unlink(missing_ok=True)
        # Single low-level write point: surfacing it covers every persistence
        # failure (cache, calibration, labels) that callers otherwise drop silently.
        log_warning(f"Failed to write YAML to {file_path}: {exc}", "YAML")
        return False


def _copy_mode(source: Path, dest: Path) -> None:
    """Give *dest* the permission bits of *source*; skip it where chmod is unsupported."""
    try:
        shutil.copymode(source, dest)
    except OSError as exc:
        if exc.errno not in _CHMOD_UNSUPPORTED_ERRNOS:
            raise
        log_debug(f"Cannot copy file mode to {dest} (no chmod on this filesystem): {exc}", "YAML")
