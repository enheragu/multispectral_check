#!/bin/bash
# Run the test suite.
# Usage: ./scripts/run_tests.sh [pytest args]
#
# Requires the venv to be set up first:  ./scripts/install.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

if [ -d "$PROJECT_DIR/.venv" ]; then
    source "$PROJECT_DIR/.venv/bin/activate"
else
    echo "ERROR: .venv not found. Run ./scripts/install.sh first."
    exit 1
fi

export QT_QPA_PLATFORM=offscreen
export PYTHONPATH="$PROJECT_DIR/src:$PYTHONPATH"

# Coverage is opt-in: it slows every line and interferes with pdb, so it is NOT
# on by default. Enable with `./scripts/run_tests.sh --cov` (or COVERAGE=1).
COV_ARGS=()
if [ "${1:-}" = "--cov" ] || [ "${COVERAGE:-}" = "1" ]; then
    [ "${1:-}" = "--cov" ] && shift
    COV_ARGS=(--cov=src --cov-config="$PROJECT_DIR/tests/.coveragerc" --cov-report=term-missing --cov-report=html)
    echo "Coverage enabled (HTML report -> htmlcov/index.html)"
fi

echo "Running tests..."
python -m pytest tests/ -v --tb=short "${COV_ARGS[@]}" "$@"
