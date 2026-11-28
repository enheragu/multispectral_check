#!/bin/bash
# Generate a diagnostic report to SEND to the developer, WITHOUT needing a crash.
# Bundles the latest logs + system info (+ coverage data if present) into
# reports/report_<version>_<ts>.zip and prints where to send it.
#
# Usage:  ./scripts/make_report.sh
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

if [ -d "$PROJECT_DIR/.venv" ]; then
    source "$PROJECT_DIR/.venv/bin/activate"
elif [ -d "$PROJECT_DIR/../venv" ]; then
    source "$PROJECT_DIR/../venv/bin/activate"
fi

export PYTHONPATH="$PROJECT_DIR/src:$PYTHONPATH"
cd "$PROJECT_DIR"

python - <<'PY'
import subprocess
from pathlib import Path
from common.crash_reporter import build_report_bundle
from config import APP_VERSION, SUPPORT_EMAIL

try:
    commit = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], cwd="src", text=True,
        stderr=subprocess.DEVNULL).strip()
except Exception:
    commit = ""

bundle = build_report_bundle(Path("."), APP_VERSION, commit, reason="make_report.sh")
print("\nDiagnostic report created:")
print(f"  {bundle.resolve()}")
print(f"\nPlease email this file to: {SUPPORT_EMAIL}")
PY
