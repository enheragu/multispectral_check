"""Which device the labelling models run on and, when CUDA cannot be used, why.

The detection and attribute models run on CUDA when torch can use it, else on the CPU,
which is much slower. check_compute_device() tells three cases apart, so the GUI and the
CLIs can warn before a model loads and let the person decide:

- CUDA usable: nothing to say.
- No NVIDIA GPU on the PCI bus (a display device of vendor 0x10de under
  ``/sys/bus/pci/devices``): the models will run on the CPU.
- An NVIDIA GPU is there but CUDA cannot use it: the reason, from torch's CUDA error and,
  when ``nvidia-smi`` fails too, its message (e.g. "Driver/library version mismatch",
  which usually follows a driver update until the computer restarts).

The same summary goes to the system information of a problem report (crash_reporter,
describe_compute_device, which does not import torch) and to the log of the CLIs. The PCI
bus is read on Linux only; elsewhere no NVIDIA GPU is found.
"""
from __future__ import annotations

import functools
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

NVIDIA_PCI_VENDOR = "0x10de"
# PCI class prefix of display controllers (VGA, 3D): a GPU, not the audio function of its card.
_DISPLAY_CLASS_PREFIX = "0x03"
_PCI_DEVICES = Path("/sys/bus/pci/devices")
_NVIDIA_SMI_TIMEOUT_S = 10


@dataclass(frozen=True)
class DeviceCheck:
    """What check_compute_device found.

    Attributes:
        cuda: torch can use CUDA; None when torch was not imported (describe_compute_device).
        nvidia_gpu: an NVIDIA GPU is on the PCI bus.
        reason: why CUDA cannot use it ('' when it can, or when nothing more is known).
    """
    cuda: Optional[bool]
    nvidia_gpu: bool
    reason: str = ""

    @property
    def summary(self) -> str:
        """One line for a log or a problem report."""
        if self.cuda:
            return "CUDA available"
        gpu = "NVIDIA GPU present" if self.nvidia_gpu else "no NVIDIA GPU found"
        state = "CUDA not checked (torch not loaded)" if self.cuda is None else "CUDA not available"
        reason = "; ".join(self.reason.splitlines())
        return f"{gpu}; {state}" + (f": {reason}" if reason else "")

    def warning(self) -> Optional[str]:
        """What to tell a person before a model loads on the CPU; None when CUDA is usable."""
        if self.cuda:
            return None
        if not self.nvidia_gpu:
            return ("No NVIDIA GPU was found, so the labelling models will run on the CPU. "
                    "That is much slower: seconds per image instead of a fraction of a second.")
        reason = f":\n\n{self.reason}" if self.reason else "."
        return (f"This computer has an NVIDIA GPU, but CUDA cannot use it{reason}\n\n"
                "This usually happens after a driver update, until the computer is restarted. "
                "Fix it and restart the app, or go on with the models on the CPU, which is much slower.")


def nvidia_gpu_present(pci_devices: Path = _PCI_DEVICES) -> bool:
    """True when a display device of NVIDIA's PCI vendor id is on the bus (Linux sysfs)."""
    try:
        devices = list(pci_devices.iterdir())
    except OSError:
        return False
    for device in devices:
        try:
            vendor = (device / "vendor").read_text().strip().lower()
            device_class = (device / "class").read_text().strip().lower()
        except OSError:
            continue
        if vendor == NVIDIA_PCI_VENDOR and device_class.startswith(_DISPLAY_CLASS_PREFIX):
            return True
    return False


def _nvidia_smi_error() -> str:
    """Why ``nvidia-smi`` fails, '' when it works."""
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return "nvidia-smi not found (is the NVIDIA driver installed?)"
    try:
        result = subprocess.run([executable], capture_output=True, text=True,
                                timeout=_NVIDIA_SMI_TIMEOUT_S, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"nvidia-smi failed: {exc}"
    if result.returncode == 0:
        return ""
    lines = (result.stdout + result.stderr).strip().splitlines()
    return f"nvidia-smi: {lines[0]}" if lines else f"nvidia-smi exited with code {result.returncode}"


@functools.lru_cache(maxsize=None)
def check_compute_device() -> DeviceCheck:
    """Whether the models can run on CUDA and, when they cannot, why.

    Imports torch. Cached: CUDA availability does not change within a process.

    Raises:
        ImportError: torch is not installed.
    """
    import torch

    if torch.cuda.is_available():
        return DeviceCheck(cuda=True, nvidia_gpu=True)
    if not nvidia_gpu_present():
        return DeviceCheck(cuda=False, nvidia_gpu=False)
    reasons: List[str] = []
    if torch.version.cuda is None:
        reasons.append(f"torch {torch.__version__} was built without CUDA")
    else:
        try:
            torch.cuda.init()
        except Exception as exc:  # noqa: BLE001 - the error is the diagnosis
            reasons.append(f"torch: {exc}")
    smi = _nvidia_smi_error()
    if smi:
        reasons.append(smi)
    return DeviceCheck(cuda=False, nvidia_gpu=True, reason="\n".join(reasons))


def describe_compute_device() -> str:
    """The device check for a problem report: complete when torch is already loaded, else
    without importing it (the PCI bus and nvidia-smi only)."""
    if "torch" in sys.modules:
        return check_compute_device().summary
    gpu = nvidia_gpu_present()
    return DeviceCheck(cuda=None, nvidia_gpu=gpu, reason=_nvidia_smi_error() if gpu else "").summary
