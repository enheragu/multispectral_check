"""Dataset locks held or probed from another process, as a viewer or CLI running at the
same time would: flock locks of this process never block itself, so these tests need a
real second process."""
import contextlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Iterator, Optional, Tuple

from backend.services.dataset_lock import LockHolder, LockState

_SRC = Path(__file__).resolve().parents[1] / "src"

# argv: kind tool release(0|1) path...  Prints 'held' once the locks are taken, then waits
# for a line on stdin; without release it exits at once, as a crash would.
_HOLD_SCRIPT = """
import os, sys
from pathlib import Path
from backend.services import dataset_lock
kind, tool, release = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
dataset_lock.set_process_holder(kind, tool)
locks = dataset_lock.acquire([Path(p) for p in sys.argv[4:]])
print("held", flush=True)
sys.stdin.readline()
if not release:
    os._exit(0)
locks.release()
"""

_PROBE_SCRIPT = """
import json, sys
from dataclasses import asdict
from backend.services import dataset_lock
state, holder = dataset_lock.probe(sys.argv[1])
print(json.dumps({"state": state.name, "holder": asdict(holder) if holder else None}))
"""


def _env() -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_SRC), env.get("PYTHONPATH")]))
    return env


@contextlib.contextmanager
def hold_in_subprocess(paths: Iterable[Path], *, kind: str = "cli", tool: str = "lock_helper",
                       release: bool = True) -> Iterator[subprocess.Popen]:
    """Hold the locks of paths in a child process for the with block; yields the process.

    On exit the child releases them (release=True) or exits without releasing (release=False,
    leaving its holder in the files as a crashed process would). The child is gone on return.
    """
    proc = subprocess.Popen(
        [sys.executable, "-c", _HOLD_SCRIPT, kind, tool, "1" if release else "0", *map(str, paths)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=_env())
    try:
        # Log lines (e.g. a recovered stale lock) may come first.
        for line in proc.stdout:
            if line.strip() == "held":
                break
        else:
            proc.wait(timeout=30)
            raise RuntimeError(f"lock holder subprocess failed:\n{proc.stderr.read()}")
        yield proc
    finally:
        if proc.poll() is None:
            proc.stdin.write("\n")
            proc.stdin.close()
        proc.wait(timeout=30)
        proc.stdout.close()
        proc.stderr.close()


def probe_in_subprocess(path: Path) -> Tuple[LockState, Optional[LockHolder]]:
    """dataset_lock.probe(path) as another process sees it."""
    result = subprocess.run([sys.executable, "-c", _PROBE_SCRIPT, str(path)], capture_output=True,
                            text=True, env=_env(), timeout=30, check=True)
    data = json.loads(result.stdout.strip().splitlines()[-1])
    holder = LockHolder(**data["holder"]) if data["holder"] else None
    return LockState[data["state"]], holder
