"""Process-wide OpenCV setup, applied by every entry point before anything imports cv2.

OpenCV's OpenCL path (the transparent API) runs some functions on the GPU when an OpenCL
device is present: findChessboardCornersSB with CALIB_CB_ACCURACY, for one, resizes the
caller's image through it. The app never wants that. The chessboard search would compete
with other jobs on the GPU (a training), and for a numpy view that is not contiguous (a
crop of a larger image) cv2 describes a buffer that runs past the end of the parent array,
which OpenCL copies to the device and back, corrupting the heap. cv2.ocl.setUseOpenCL(False)
only applies to the calling thread; the OPENCV_OPENCL_RUNTIME environment variable, read by
OpenCV when it first looks for OpenCL, turns it off for every thread of the process.

The entry points call disable_opencl() first: the GUI (main.py), every scripts/*_cli.py
(through backend/utils/cli.py, which they import before anything else), the screenshot
script and the test suite (tests/conftest.py).
"""
from __future__ import annotations

import os
import sys

_OPENCL_RUNTIME_ENV = "OPENCV_OPENCL_RUNTIME"
_OPENCL_DISABLED = "disabled"


def disable_opencl() -> None:
    """Turn OpenCV's OpenCL off for the whole process; must run before cv2 is first imported.

    Raises RuntimeError if cv2 was imported already without it, since OpenCV may have
    found and used OpenCL by then. Calling it again is harmless.
    """
    if "cv2" in sys.modules and os.environ.get(_OPENCL_RUNTIME_ENV) != _OPENCL_DISABLED:
        raise RuntimeError("disable_opencl() must run before cv2 is imported (see common/opencv_runtime.py)")
    os.environ[_OPENCL_RUNTIME_ENV] = _OPENCL_DISABLED
