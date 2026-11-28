#!/bin/bash
# Run the GUI under coverage to see which code REAL USAGE exercises
# (dead-code / feature-usage analysis) -- this is NOT test coverage.
#
# Usage:
#   ./scripts/run_app_coverage.sh           # launch the app under coverage (accumulates)
#   ./scripts/run_app_coverage.sh report    # combine this version's runs -> HTML + terminal
#   ./scripts/run_app_coverage.sh package   # combine + bundle data+HTML+manifest into a tar.gz
#
# Notes:
# - Uses sys.monitoring (COVERAGE_CORE=sysmon): once a line is seen the interpreter
#   disables the event for it, so hot loops barely pay -- viable for an interactive
#   session. Trade-off: line coverage only (no branch), which is exactly what usage
#   analysis wants.
# - Data is keyed by APP_VERSION and accumulated in parallel mode, so multiple
#   sessions add up but DIFFERENT versions never mix (coverage maps recorded lines to
#   the CURRENT source on disk, so a cross-version combine would be meaningless).
# - "not covered in one session" != "dead": error handlers, rare dialogs and edge
#   cases need representative usage. Treat low coverage as a hint, confirm with vulture.
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

if [ -d "$PROJECT_DIR/.venv" ]; then
    source "$PROJECT_DIR/.venv/bin/activate"
else
    echo "ERROR: .venv not found. Run ./scripts/install.sh first."
    exit 1
fi

export PYTHONPATH="$PROJECT_DIR/src:$PYTHONPATH"
export COVERAGE_CORE=sysmon

cd "$PROJECT_DIR"
VERSION="$(python -c 'from config import APP_VERSION; print(APP_VERSION)')"
DATA_DIR="$PROJECT_DIR/.coverage_usage"
mkdir -p "$DATA_DIR"
export COVERAGE_FILE="$DATA_DIR/.coverage.$VERSION"

if [ "${1:-}" = "report" ]; then
    coverage combine
    coverage html -d "htmlcov_usage_$VERSION"
    coverage report
    echo "Usage report (version $VERSION) -> htmlcov_usage_$VERSION/index.html"
elif [ "${1:-}" = "package" ]; then
    coverage combine || true
    HTML_DIR="htmlcov_usage_$VERSION"
    coverage html -d "$HTML_DIR"
    TS="$(date +%Y%m%d_%H%M%S)"
    STAGE="$DATA_DIR/pkg_$VERSION"
    rm -rf "$STAGE"; mkdir -p "$STAGE"
    {
        echo "app_version: $VERSION"
        echo "packaged_at: $(date -Iseconds)"
        echo "host: $(hostname)"
        echo "coverage_total: $(coverage report 2>/dev/null | tail -1)"
    } > "$STAGE/manifest.txt"
    cp "$COVERAGE_FILE" "$STAGE/coverage.$VERSION.data" 2>/dev/null || true
    cp -r "$HTML_DIR" "$STAGE/html"
    OUT="coverage_${VERSION}_${TS}.tar.gz"
    tar -czf "$OUT" -C "$STAGE" .
    rm -rf "$STAGE"
    echo "Packaged coverage (version $VERSION) -> $OUT"
else
    echo "Launching app under coverage (version $VERSION). Use it normally, then close it."
    echo "Accumulate across sessions, then: ./scripts/run_app_coverage.sh report"
    coverage run --parallel-mode --source=src src/main.py "$@"
fi
