"""Which code is running: the git commit shown at startup and written into diagnostic bundles.

The app, Help > Report a problem… and ``scripts/make_report.sh`` all ask here, so the commit
in a bundle is read the same way wherever it was made.
"""
from __future__ import annotations

import subprocess
from pathlib import Path


def app_commit(project_root: Path) -> str:
    """Short hash of HEAD in the checkout at project_root; "" without git or outside a checkout."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(project_root), text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""
