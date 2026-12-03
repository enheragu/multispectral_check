"""Provenance stamps (common/provenance.py)."""
from __future__ import annotations

import ast
from datetime import datetime
from pathlib import Path

import pytest

from common import provenance
from common.provenance import (
    ORIGIN_CLI,
    ORIGIN_DETECTOR,
    ORIGIN_MANUAL,
    ORIGIN_PROPAGATION,
    default_author,
    is_manual,
    labeller,
    now_iso,
    set_labeller,
    stamp,
    sweep_origin,
)
from config import APP_VERSION


@pytest.fixture(autouse=True)
def _reset_labeller():
    set_labeller(None)
    yield
    set_labeller(None)


def test_stamp_keys_and_values():
    result = stamp(ORIGIN_DETECTOR)
    assert set(result) == {"at", "by", "app_version", "origin"}
    assert result["origin"] == ORIGIN_DETECTOR
    assert result["app_version"] == APP_VERSION
    assert result["by"] == default_author()


def test_timestamps_are_tz_aware_in_seconds():
    for value in (stamp(ORIGIN_MANUAL)["at"], now_iso()):
        parsed = datetime.fromisoformat(value)
        assert parsed.utcoffset() is not None
        assert parsed.microsecond == 0
        assert value[-6] in "+-" and value[-3] == ":"


def test_default_author_is_user_at_host():
    user, _, host = default_author().partition("@")
    assert user and host


def test_labeller_override_and_reset():
    assert labeller() == default_author()
    set_labeller("  alice ")
    assert labeller() == "alice"
    assert stamp(ORIGIN_MANUAL)["by"] == "alice"
    assert stamp(ORIGIN_MANUAL, by="bob")["by"] == "bob"
    set_labeller("")
    assert labeller() == default_author()
    set_labeller("carol")
    set_labeller(None)
    assert stamp(ORIGIN_CLI)["by"] == default_author()


def test_sweep_origin():
    assert sweep_origin("quality") == "sweep:quality"
    with pytest.raises(ValueError):
        sweep_origin("")


def test_stamp_requires_origin():
    with pytest.raises(ValueError):
        stamp("")


def test_is_manual():
    assert is_manual(stamp(ORIGIN_MANUAL)) is True
    assert is_manual(None) is False
    assert is_manual({}) is False
    for origin in (ORIGIN_DETECTOR, ORIGIN_PROPAGATION, ORIGIN_CLI, sweep_origin("intrinsic")):
        assert is_manual(stamp(origin)) is False


def test_module_imports_only_config():
    tree = ast.parse(Path(provenance.__file__).read_text(encoding="utf-8"))
    local = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            local.add(node.module.split(".")[0])
        elif isinstance(node, ast.Import):
            local.update(alias.name.split(".")[0] for alias in node.names)
    assert not local & {"backend", "frontend", "common", "PyQt6"}
    assert "config" in local
