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
from pathlib import Path
from common.crash_reporter import build_report_bundle
from common.version_info import app_commit
from config import APP_VERSION, SUPPORT_EMAIL

bundle = build_report_bundle(Path("."), APP_VERSION, app_commit(Path(".")), reason="make_report.sh")
print("\nDiagnostic report created:")
print(f"  {bundle.resolve()}")
print(f"\nPlease email this file to: {SUPPORT_EMAIL}")
PY
