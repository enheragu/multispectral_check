#!/bin/bash
# Regenerate requirements.lock (exact, reproducible versions) from requirements.txt.
#
# uv keeps the versions already pinned in requirements.lock unless told otherwise:
#   scripts/update_lock.sh                                  # resolve only what changed in requirements.txt
#   scripts/update_lock.sh --upgrade-package opencv-python  # bump one package (then re-test)
#   scripts/update_lock.sh --upgrade                        # bump everything allowed (then re-test)
#
# After any bump, run scripts/run_tests.sh plus a chessboard auto-search and a calibration solve
# before committing the new lock.
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

PYTHON_VERSION="$(cat .python-version)"

uv pip compile requirements.txt \
    --universal \
    --python-version "$PYTHON_VERSION" \
    --custom-compile-command "scripts/update_lock.sh" \
    -o requirements.lock \
    "$@"
