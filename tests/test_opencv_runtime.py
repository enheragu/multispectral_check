"""OpenCV's OpenCL is off in every process the app starts (common/opencv_runtime.py).

With OpenCL on, findChessboardCornersSB ran on the GPU and, for a crop of a larger image, copied
memory past the end of the image to the device and back: a rare heap corruption during the
chessboard search. Each entry point is started as the user starts it, in a fresh process whose
environment does not disable OpenCL, and is stopped at its first import of cv2 to check that
OpenCL is off by then. OpenCV is never asked about OpenCL while it is still on, as that would
initialise the GPU.
"""
import os
import subprocess
import sys
from pathlib import Path

import cv2
import pytest

from common.opencv_runtime import disable_opencl

REPO = Path(__file__).resolve().parents[1]

# Runs ENTRY with its arguments as `python ENTRY ...` would (its folder first on sys.path) and
# stops at the first import of cv2: exit 3 if OpenCL was not disabled by then, else print
# haveOpenCL. An entry point that never imports cv2 at module level (main.py, the CLIs, run
# with a name other than __main__) is followed by an import of cv2 here, as its main() does.
_PROBE = r"""
import importlib, importlib.abc, os, runpy, sys

class StopAtCv2(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name != "cv2":
            return None
        sys.meta_path.remove(self)
        runtime = os.environ.get("OPENCV_OPENCL_RUNTIME")
        if runtime != "disabled":
            print(f"cv2 imported with OPENCV_OPENCL_RUNTIME={runtime!r}", flush=True)
            os._exit(3)
        cv2 = importlib.import_module("cv2")
        print(f"haveOpenCL={cv2.ocl.haveOpenCL()}", flush=True)
        os._exit(0)

entry = sys.argv[1]
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(entry))
sys.meta_path.insert(0, StopAtCv2())
runpy.run_path(entry, run_name="opencv_runtime_probe")
import cv2
"""


def _probe(entry: Path, *args: str, tmp_path: Path) -> subprocess.CompletedProcess:
    env = {key: value for key, value in os.environ.items() if key != "OPENCV_OPENCL_RUNTIME"}
    env.update(QT_QPA_PLATFORM="offscreen", TMPDIR=str(tmp_path), HOME=str(tmp_path / "home"))
    return subprocess.run([sys.executable, "-c", _PROBE, str(entry), *args], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=300)


def _entry_points(tmp_path: Path):
    workspace = tmp_path / "empty_workspace"
    workspace.mkdir()
    yield REPO / "src" / "main.py", ()
    for script in sorted((REPO / "scripts").glob("*_cli.py")):
        yield script, ()
    yield REPO / "scripts" / "docs" / "capture_screenshots.py", ("--workspace", str(workspace))


def test_every_entry_point_disables_opencl_before_importing_cv2(tmp_path):
    entries = list(_entry_points(tmp_path))
    assert len(entries) >= 4  # main.py, both CLIs, the screenshot script
    for entry, args in entries:
        result = _probe(entry, *args, tmp_path=tmp_path)
        assert result.returncode == 0 and result.stdout.strip().endswith("haveOpenCL=False"), (
            f"{entry.relative_to(REPO)}: rc={result.returncode}\n{result.stdout}\n{result.stderr[-2000:]}")


def test_the_probe_catches_an_entry_point_that_imports_cv2_first(tmp_path):
    script = tmp_path / "imports_cv2_first.py"
    script.write_text("import cv2\n")
    result = _probe(script, tmp_path=tmp_path)
    assert result.returncode == 3 and "OPENCV_OPENCL_RUNTIME=None" in result.stdout


def test_the_test_suite_runs_with_opencl_off():
    assert os.environ.get("OPENCV_OPENCL_RUNTIME") == "disabled"  # checked first: see the docstring
    assert not cv2.ocl.haveOpenCL()


def test_disabling_after_cv2_was_imported_fails_fast(monkeypatch):
    monkeypatch.delenv("OPENCV_OPENCL_RUNTIME")
    with pytest.raises(RuntimeError, match="before cv2 is imported"):
        disable_opencl()
    assert "OPENCV_OPENCL_RUNTIME" not in os.environ
