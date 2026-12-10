"""Provenance stamps: the only place that records who set a value, when and how.

A stamp is a plain dict ``{at, by, app_version, origin}``:

- ``at``: local time with UTC offset, ISO 8601 in seconds (``2026-12-01T12:10:00+01:00``).
- ``by``: the labeller name set with :func:`set_labeller`, else ``user@host``.
- ``app_version``: :data:`config.APP_VERSION` of the process that wrote it.
- ``origin``: one of the ``ORIGIN_*`` values or :func:`sweep_origin`.

Labels (annotations, suggestions), marks, calibration flags, delete records and
corner files all store stamps built here. Data written before provenance existed
has none and stays that way: dates are never invented, and a missing stamp counts
as automatic (:func:`is_manual`).

This module imports only ``config``, so backend, frontend and CLIs can share it.
"""
from __future__ import annotations

import getpass
import socket
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any, Dict, Mapping, Optional

from config import APP_VERSION

# Origins of a stamped value.
ORIGIN_MANUAL = "manual"            # set or reviewed by a person in the GUI
ORIGIN_DETECTOR = "detector"        # proposed by a detection model
ORIGIN_PROPAGATION = "propagation"  # copied from a neighbouring frame
ORIGIN_ATTRIBUTE_MODEL = "attribute-model"  # attribute values suggested by an attribute model
ORIGIN_CLI = "cli"                  # written by a command-line tool
# Origin of an autolabel *run* launched from the GUI (the run registry records
# gui | cli). Never stored on a label, mark or calibration flag.
ORIGIN_GUI = "gui"

_SWEEP_PREFIX = "sweep:"

# Process-level labeller name; None means "use default_author()". The GUI sets it
# from preferences and the CLIs from --labeller (headless runs read no preferences).
_labeller: Optional[str] = None


def sweep_origin(name: str) -> str:
    """Origin of a value set by an automatic sweep, e.g. ``sweep:quality``."""
    if not name:
        raise ValueError("sweep_origin() needs a sweep name")
    return f"{_SWEEP_PREFIX}{name}"


@lru_cache(maxsize=1)
def host_name() -> str:
    """Host name of this machine (resolved once)."""
    return socket.gethostname()


@lru_cache(maxsize=1)
def user_name() -> str:
    """Login name of this process's user (resolved once)."""
    return getpass.getuser()


def default_author() -> str:
    """``user@host`` of this process."""
    return f"{user_name()}@{host_name()}"


def set_labeller(name: Optional[str]) -> None:
    """Set the process-wide labeller name used as ``by``; None or blank resets it."""
    global _labeller
    _labeller = (name or "").strip() or None


def labeller() -> str:
    """The ``by`` value new stamps get: the labeller name, else :func:`default_author`."""
    return _labeller or default_author()


def now_iso() -> str:
    """Current local time, tz-aware ISO 8601 in seconds."""
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def parse_iso(value: Any) -> Optional[datetime]:
    """Parse an ISO 8601 timestamp into a tz-aware datetime; None for anything else.

    Accepts an explicit offset (:func:`now_iso`, ``+00:00``), a naive UTC time with a
    trailing ``Z`` (``datetime.utcnow().isoformat() + "Z"``) and the ``+00:00Z`` that some
    calibration files carry. A naive time without ``Z`` is ambiguous and gives None.
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    zulu = text.endswith("Z")
    if zulu:
        text = text[:-1]
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc) if zulu else None
    if zulu and parsed.utcoffset():
        return None  # "+01:00Z" contradicts itself
    return parsed


def stamp(origin: str, *, by: Optional[str] = None) -> Dict[str, str]:
    """Build a new provenance stamp; ``by`` overrides the process labeller."""
    if not origin:
        raise ValueError("stamp() needs an origin")
    return {
        "at": now_iso(),
        "by": by or labeller(),
        "app_version": APP_VERSION,
        "origin": origin,
    }


def is_manual(provenance: Optional[Mapping[str, Any]]) -> bool:
    """True when the stamp says a person set the value; a missing stamp is automatic."""
    return bool(provenance) and provenance.get("origin") == ORIGIN_MANUAL
