"""Per-dataset advisory lock: one writer process per dataset (GUI or CLI).

Each dataset folder holds a ``.dataset.lock`` file (config.dataset_lock_filename). A
process that writes the dataset holds an exclusive ``flock`` on it and writes its
:class:`LockHolder` (kind, tool, pid, host, user, app version, start time) into it, so
another process can say who holds the dataset. Releasing empties the file and keeps it:
the folder's mtime changes only when the file is first created, so the workspace table
cache is not invalidated on every open and close.

- The kernel owns the lock: it is released when the process exits or crashes, so a
  holder left in the file by a dead process on this host is stale, and the next acquire
  recovers it (logged as 'recovered').
- A holder from another host means the file was copied with the dataset (a backup or a
  synced disk): flock cannot see that host's process, so acquire refuses it as FOREIGN
  unless the caller takes it over explicitly. Two machines with the same host name would
  treat each other's copied lock as stale.
- Reentrant within a process: the GUI worker that runs on the viewer's own dataset
  acquires it again as a no-op. A collection locks every child, sorted, all or nothing.
- The lock belongs to the open file description, so a child made by fork() without exec
  would inherit it. The app uses threads only; the file is opened with O_CLOEXEC.
- Meant for local disks (the datasets live on ext4). On network filesystems flock may
  not reach other machines.

Every process sets its holder identity once with :func:`set_process_holder` before it
acquires anything. A batch over many datasets (autolabel_runner, chessboard_batch) takes
each one with :func:`acquire_or_skip` and goes on past the ones it cannot lock, reporting
a :class:`LockSkip` for each, as write_dataset does. Qt-free: the viewer and the CLIs
share it.
"""
from __future__ import annotations

import errno
import fcntl
import os
import threading
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Tuple, Union

import yaml

from common.log_utils import log_info, log_warning
from common.provenance import host_name, now_iso, user_name
from config import APP_VERSION, get_config

HOLDER_KINDS = ("gui", "cli")

# errno values meaning the lock cannot be taken on this filesystem at all.
_UNAVAILABLE_ERRNOS = frozenset({errno.EROFS, errno.EACCES, errno.ENOLCK})


@dataclass(frozen=True)
class LockHolder:
    """Who holds a dataset: written into the lock file while it is held."""
    kind: str  # one of HOLDER_KINDS
    tool: str
    pid: int
    host: str
    user: str
    app_version: str
    started_at: str = field(default_factory=now_iso)

    def describe(self) -> str:
        """One line for messages, e.g. ``viewer (gui) pid 123, alice@lab, since 2026-...``."""
        return (f"{self.tool} ({self.kind}) pid {self.pid}, {self.user}@{self.host}, "
                f"since {self.started_at}")


class LockState(Enum):
    FREE = "free"            # nobody holds it (the file may be missing, empty or stale)
    HELD_HERE = "held_here"  # this process holds it
    IN_USE = "in_use"        # another live process on this host holds it
    FOREIGN = "foreign"      # the file names a holder on another host


class LockRefusal(Enum):
    """Why a dataset could not be locked: the one list of lock refusals. DatasetWriteStatus
    takes its lock members from it, so every report words them alike (ui_messages)."""
    IN_USE = "in_use"            # another process on this host holds it
    FOREIGN = "foreign"          # its lock names a holder on another host
    UNAVAILABLE = "unavailable"  # its lock file cannot be created or locked (read-only, no permission)

    @property
    def tag(self) -> str:
        """Short words for this refusal in logs and CLI reports ("in use", "locked on another
        host", "cannot be locked"); the GUI words them in ui_messages."""
        return _REFUSAL_TAGS[self]


_REFUSAL_TAGS = {
    LockRefusal.IN_USE: "in use",
    LockRefusal.FOREIGN: "locked on another host",
    LockRefusal.UNAVAILABLE: "cannot be locked",
}


@dataclass(frozen=True)
class LockSkip:
    """A dataset a batch skipped, or would skip, because it could not lock it."""
    refusal: LockRefusal
    holder: Optional[LockHolder] = None  # IN_USE, FOREIGN: who holds it (None when not readable)
    detail: str = ""  # UNAVAILABLE: why the lock failed

    def describe(self) -> str:
        """One line for logs and CLI reports: the refusal's tag, then who holds it or why."""
        if self.refusal is LockRefusal.UNAVAILABLE:
            return f"{self.refusal.tag} ({self.detail})"
        holder = self.holder.describe() if self.holder else "another process (holder not readable yet)"
        return f"{self.refusal.tag} by {holder}"


class DatasetInUseError(Exception):
    """Some dataset is held by another process.

    holders maps each refused dataset folder to its holder, None when the holder could not
    be read (the other process was still writing it). foreign is True when every refused
    dataset is held by another host, which acquire(take_over_foreign=True) can override.
    """

    def __init__(self, holders: Mapping[Path, Optional[LockHolder]], foreign: bool) -> None:
        self.holders: Dict[Path, Optional[LockHolder]] = dict(holders)
        self.foreign = foreign
        lines = [f"{path}: {holder.describe() if holder else 'held by another process'}"
                 for path, holder in self.holders.items()]
        super().__init__("Dataset in use: " + "; ".join(lines))


class LockUnavailableError(Exception):
    """The lock file cannot be created or locked (read-only filesystem, no permission, no flock).

    path is the dataset folder whose lock failed: for a collection, the child that could not be locked.
    """

    def __init__(self, path: Path, reason: str) -> None:
        self.path = path
        self.reason = reason
        super().__init__(f"Cannot lock {path}: {reason}")


_HOLDER_FIELDS = frozenset(LockHolder.__dataclass_fields__)


@dataclass
class _Held:
    fd: int
    count: int
    holder: LockHolder


# (kind, tool) set by set_process_holder; the registry of the locks this process holds,
# keyed by resolved dataset folder. _registry_lock serializes every acquire, release and probe.
_process_identity: Optional[Tuple[str, str]] = None
_registry: Dict[Path, _Held] = {}
_registry_lock = threading.Lock()


def set_process_holder(kind: str, tool: str) -> None:
    """Set what this process writes into the locks it takes: kind 'gui' or 'cli', and its tool name."""
    global _process_identity
    if kind not in HOLDER_KINDS:
        raise ValueError(f"Lock holder kind must be one of {HOLDER_KINDS}, got {kind!r}")
    if not tool:
        raise ValueError("set_process_holder() needs a tool name")
    _process_identity = (kind, tool)


def held_paths() -> List[Path]:
    """The resolved dataset folders this process holds, sorted."""
    with _registry_lock:
        return sorted(_registry)


def probe(path: Path) -> Tuple[LockState, Optional[LockHolder]]:
    """State of a dataset's lock and its holder; takes nothing and writes nothing.

    It tests the flock with a shared lock released at once: an acquire racing with it in
    another process can see the dataset busy for that instant.
    """
    resolved = Path(path).resolve()
    with _registry_lock:
        held = _registry.get(resolved)
        if held is not None:
            return LockState.HELD_HERE, held.holder
        try:
            fd = os.open(_lock_file(resolved), os.O_RDONLY | os.O_CLOEXEC)
        except FileNotFoundError:
            return LockState.FREE, None
        except OSError as exc:
            raise _unavailable(resolved, exc) from exc
        try:
            if not _try_flock(fd, fcntl.LOCK_SH, resolved):
                return LockState.IN_USE, _read_holder(fd, strict=False)
            holder = _read_holder(fd, strict=False)
            if holder is not None and holder.host != host_name():
                return LockState.FOREIGN, holder
            return LockState.FREE, None
        finally:
            os.close(fd)


class DatasetLocks:
    """The locks one acquire() took; release() (or leaving the with block) gives them back once."""

    def __init__(self, paths: List[Path]) -> None:
        self.paths = paths
        self._released = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        with _registry_lock:
            for path in self.paths:
                _release_one(path)

    def __enter__(self) -> "DatasetLocks":
        return self

    def __exit__(self, *exc_info) -> None:
        self.release()


def acquire(paths: Iterable[Path], *, take_over_foreign: bool = False) -> DatasetLocks:
    """Lock every dataset folder in paths, all or nothing.

    Raises DatasetInUseError listing every dataset another process holds (none is kept
    locked then), LockUnavailableError when a lock file cannot be created or locked, and
    RuntimeError before set_process_holder(). A lock left by another host is refused
    unless take_over_foreign.
    """
    identity = _process_identity
    if identity is None:
        raise RuntimeError("dataset_lock.set_process_holder() must be called before acquire()")
    resolved = sorted({Path(path).resolve() for path in paths})
    taken: List[Path] = []
    refused: Dict[Path, Optional[LockHolder]] = {}
    all_foreign = True
    with _registry_lock:
        try:
            for path in resolved:
                try:
                    _acquire_one(path, identity, take_over_foreign)
                except DatasetInUseError as exc:
                    refused.update(exc.holders)
                    all_foreign = all_foreign and exc.foreign
                    continue
                taken.append(path)
        except BaseException:
            for path in taken:
                _release_one(path)
            raise
        if refused:
            for path in taken:
                _release_one(path)
            raise DatasetInUseError(refused, all_foreign)
    return DatasetLocks(taken)


def acquire_or_skip(path: Path) -> Union[DatasetLocks, LockSkip]:
    """acquire([path]) for a batch that goes on past the datasets it cannot lock.

    Returns the locks when taken, else why the dataset is skipped: held by another
    process, by another host, or its lock file cannot be created or locked (logged).
    """
    try:
        return acquire([path])
    except (DatasetInUseError, LockUnavailableError) as exc:
        skip = lock_skip(exc)
    log_warning(f"{path} skipped: {skip.describe()}", "LOCK")
    return skip


def lock_skip(exc: Union[DatasetInUseError, LockUnavailableError]) -> LockSkip:
    """Why a dataset is skipped, from the error its acquire raised: the one mapping of the
    lock errors to refusals (acquire_or_skip, dataset_session.write_dataset)."""
    if isinstance(exc, LockUnavailableError):
        return LockSkip(LockRefusal.UNAVAILABLE, detail=exc.reason)
    refusal = LockRefusal.FOREIGN if exc.foreign else LockRefusal.IN_USE
    return LockSkip(refusal, holder=next(iter(exc.holders.values()), None))


def probe_skip(path: Path) -> Optional[LockSkip]:
    """What acquire_or_skip would skip the dataset for now (probe; takes and writes nothing);
    None when it could take it. A free lock whose file this process cannot write (or, with
    no lock file, create: a read-only folder) is UNAVAILABLE, as the acquire would find."""
    try:
        state, holder = probe(path)
    except LockUnavailableError as exc:
        return LockSkip(LockRefusal.UNAVAILABLE, detail=exc.reason)
    if state is LockState.IN_USE:
        return LockSkip(LockRefusal.IN_USE, holder=holder)
    if state is LockState.FOREIGN:
        return LockSkip(LockRefusal.FOREIGN, holder=holder)
    if state is LockState.FREE:
        lock_file = _lock_file(Path(path).resolve())
        if not os.access(lock_file if lock_file.exists() else lock_file.parent, os.W_OK):
            return LockSkip(LockRefusal.UNAVAILABLE, detail="not writable")
    return None


def _lock_file(dataset_dir: Path) -> Path:
    return dataset_dir / get_config().dataset_lock_filename


def _unavailable(path: Path, exc: OSError) -> Exception:
    """LockUnavailableError for the errnos that rule the lock out, else exc itself."""
    if exc.errno in _UNAVAILABLE_ERRNOS:
        return LockUnavailableError(path, exc.strerror)
    return exc


def _try_flock(fd: int, mode: int, path: Path) -> bool:
    """flock(mode | LOCK_NB): False when another open file holds it."""
    try:
        fcntl.flock(fd, mode | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    except OSError as exc:
        raise _unavailable(path, exc) from exc
    return True


def _acquire_one(path: Path, identity: Tuple[str, str], take_over_foreign: bool) -> None:
    held = _registry.get(path)
    if held is not None:
        held.count += 1
        return
    lock_file = _lock_file(path)
    # A lock file deleted or replaced between open() and flock() leaves us locking an
    # orphan inode: retry once on the file now at that path.
    for _attempt in range(2):
        try:
            fd = os.open(lock_file, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
        except OSError as exc:
            raise _unavailable(path, exc) from exc
        try:
            locked = _try_flock(fd, fcntl.LOCK_EX, path)
            if not locked:
                raise DatasetInUseError({path: _read_holder(fd, strict=False)}, False)
            if _same_inode(fd, lock_file):
                _take(path, fd, identity, take_over_foreign)
                return
        except BaseException:
            os.close(fd)
            raise
        os.close(fd)
    raise LockUnavailableError(path, f"{lock_file.name} keeps being replaced")


def _same_inode(fd: int, lock_file: Path) -> bool:
    try:
        on_disk = os.stat(lock_file)
    except FileNotFoundError:
        return False
    opened = os.fstat(fd)
    return (opened.st_dev, opened.st_ino) == (on_disk.st_dev, on_disk.st_ino)


def _take(path: Path, fd: int, identity: Tuple[str, str], take_over_foreign: bool) -> None:
    """With the flock held on fd: check the previous holder, write ours, register it."""
    try:
        previous = _read_holder(fd, strict=True)
    except ValueError as exc:
        log_warning(f"{path}: recovered an unreadable lock file ({exc})", "LOCK")
        previous = None
    if previous is not None:
        if previous.host != host_name():
            if not take_over_foreign:
                raise DatasetInUseError({path: previous}, True)
            log_warning(f"{path}: took over the lock of {previous.describe()}", "LOCK")
        else:
            # We hold the flock, so the process that wrote this no longer does: it died
            # (or released without emptying the file).
            log_info(f"{path}: recovered the stale lock of {previous.describe()}", "LOCK")
    kind, tool = identity
    holder = LockHolder(kind=kind, tool=tool, pid=os.getpid(), host=host_name(),
                        user=user_name(), app_version=APP_VERSION)
    data = yaml.safe_dump(asdict(holder), sort_keys=False).encode("utf-8")
    # In place: replacing the file would leave our flock on an orphan inode.
    os.ftruncate(fd, 0)
    os.pwrite(fd, data, 0)
    os.fsync(fd)
    _registry[path] = _Held(fd=fd, count=1, holder=holder)


def _release_one(path: Path) -> None:
    held = _registry[path]
    held.count -= 1
    if held.count > 0:
        return
    del _registry[path]
    try:
        os.ftruncate(held.fd, 0)
    finally:
        os.close(held.fd)  # closing the last descriptor releases the flock


def _read_holder(fd: int, *, strict: bool) -> Optional[LockHolder]:
    """The holder written in the lock file, None when it is empty.

    Unreadable content raises ValueError when strict, else gives None (a holder still
    being written looks like that to another process).
    """
    try:
        raw = os.pread(fd, os.fstat(fd).st_size, 0).decode("utf-8")
        if not raw.strip():
            return None
        data = yaml.safe_load(raw)
        if not isinstance(data, dict):
            raise ValueError("not a mapping")
        if set(data) != _HOLDER_FIELDS:
            raise ValueError(f"fields {sorted(data)}")
        holder = LockHolder(**data)
        if not isinstance(holder.pid, int) or not holder.host:
            raise ValueError("no pid or host")
        return holder
    except (ValueError, TypeError, UnicodeDecodeError, yaml.YAMLError) as exc:
        if strict:
            raise ValueError(f"unreadable lock content: {exc}") from exc
        return None
