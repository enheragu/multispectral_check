"""Layering guard (ratchet): backend must not depend 'up' on the frontend.

`backend/services` should not import `frontend.*` nor `PyQt6.QtWidgets` (UI widgets/
dialogs). Imaging-only Qt (`QtGui`/`QtCore`: QPixmap/QPainter/QColor) is an accepted
convention and is NOT flagged.

There are known pre-existing violations (the AUDIT's principle-1 findings). They are
listed in BASELINE so this test fails on any NEW one. As each is fixed, remove it from
BASELINE — the `stale` check forces the baseline to shrink and never grow.
"""
import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
BACKEND = SRC / "backend"

BASELINE = set()  # No known violations: backend/services is free of frontend/QtWidgets imports.

_PATTERN = re.compile(
    r"(?:from|import)\s+frontend"
    r"|from\s+PyQt6\.QtWidgets"
    r"|from\s+PyQt6\s+import\s+QtWidgets"
)


def _current_offenders():
    offenders = set()
    for py in BACKEND.rglob("*.py"):
        if _PATTERN.search(py.read_text(encoding="utf-8")):
            offenders.add(py.relative_to(SRC).as_posix())
    return offenders


def test_no_new_backend_to_frontend_or_qtwidgets_imports():
    offenders = _current_offenders()
    new = offenders - BASELINE
    assert not new, (
        "New layering violations (backend importing frontend/QtWidgets):\n  "
        + "\n  ".join(sorted(new))
    )


def test_baseline_does_not_contain_already_fixed_entries():
    # Keep the ratchet honest: once a violation is fixed, it must be dropped from BASELINE.
    stale = BASELINE - _current_offenders()
    assert not stale, (
        "These no longer violate — remove them from BASELINE:\n  " + "\n  ".join(sorted(stale))
    )
