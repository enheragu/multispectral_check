"""Configuración compartida de pytest."""
import os

import pytest
from pathlib import Path
import tempfile

# Without a display, Qt aborts the whole run (qFatal) instead of raising, so tests
# that build a QApplication use the offscreen platform unless one is set already.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from common.opencv_runtime import disable_opencl  # noqa: E402

disable_opencl()  # as the app does, before anything imports cv2: no test runs OpenCV on the GPU

from backend.services import dataset_lock  # noqa: E402
from backend.utils import cli, table_writer  # noqa: E402
from viewer_harness import point_app_home  # noqa: E402 - after the Qt platform is chosen
import backend.utils.cache as _app_cache  # noqa: E402


def _file_state(path):
    """(exists, mtime_ns, size) of a file, to notice any write to it."""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return (False, None, None)
    return (True, stat.st_mtime_ns, stat.st_size)


# The developer's real app cache, read before any test patches HOME or CACHE_FILE.
_REAL_APP_CACHE = _app_cache.CACHE_FILE
_REAL_APP_CACHE_STATE = _file_state(_REAL_APP_CACHE)


def pytest_configure(config):
    """Registrar marcadores personalizados."""
    config.addinivalue_line(
        "markers", "stable: marks tests as stable (should not be modified - if it fails, bug is in code)"
    )


@pytest.fixture
def tmp_path():
    """Directorio temporal para tests."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture(scope="session", autouse=True)
def real_app_cache_untouched():
    """Fail the run if any test wrote the developer's real app cache (isolated_app_home must hold)."""
    yield
    if _file_state(_REAL_APP_CACHE) != _REAL_APP_CACHE_STATE:
        pytest.fail(f"The real app cache {_REAL_APP_CACHE} changed during the test run "
                    "(a test escaped isolated_app_home, or a viewer running meanwhile saved it)", pytrace=False)


@pytest.fixture(autouse=True)
def isolated_app_home(tmp_path, monkeypatch):
    """No test reads or writes the developer's real ~/.config cache: HOME goes to tmp_path."""
    point_app_home(tmp_path, monkeypatch)


@pytest.fixture(autouse=True)
def usable_gpu(monkeypatch):
    """The labelling models see a usable CUDA GPU (no CPU warning, nothing refused), whatever
    the machine running the tests has; a test that needs another case patches it again."""
    from common import compute_device

    monkeypatch.setattr(compute_device, "check_compute_device",
                        lambda: compute_device.DeviceCheck(cuda=True, nvidia_gpu=True))


@pytest.fixture(autouse=True)
def isolated_cli_logs(tmp_path, monkeypatch):
    """The default log of a command-line tool goes under tmp_path/project, not the repository's logs/."""
    monkeypatch.setattr(cli, "PROJECT_ROOT", tmp_path / "project")


@pytest.fixture(autouse=True)
def isolated_table_logs(tmp_path, monkeypatch):
    """Table logs (workspace sweep summary, calibration outliers) go to tmp_path, not the repository's logs/.

    The default is patched on the function object itself, so the modules that imported the
    function by name use it too.
    """
    monkeypatch.setitem(table_writer.write_table_to_log.__kwdefaults__, "logs_dir", tmp_path / "logs")


@pytest.fixture(autouse=True)
def dataset_lock_holder():
    """Tests take dataset locks as a viewer would (the viewer and CLIs name themselves at startup)."""
    dataset_lock.set_process_holder("gui", "pytest")


@pytest.fixture(autouse=True)
def release_dataset_sessions():
    """Each test ends like a process exit: every DatasetSession it made is reset, freeing its locks.

    Not built on monkeypatch, so the reset runs after the test's own patches are undone.
    """
    from backend.services.dataset_session import DatasetSession
    sessions = []  # strong references: a collected session would leave its locks registered
    original_init = DatasetSession.__init__

    def tracking_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        sessions.append(self)

    DatasetSession.__init__ = tracking_init
    try:
        yield
    finally:
        DatasetSession.__init__ = original_init
        for session in sessions:
            session.reset_state()


@pytest.fixture
def sample_workspace(tmp_path):
    """
    Creates a sample workspace structure with collections containing datasets.
    Structure: workspace/collection/dataset/{lwir,visible}/
    """
    workspace = tmp_path / "test_workspace"
    workspace.mkdir()

    # Collection with 2 child datasets
    col1 = workspace / "collection_1"
    col1.mkdir()

    # Dataset 1 inside collection
    ds1 = col1 / "dataset_1"
    ds1.mkdir()
    (ds1 / "lwir").mkdir()
    (ds1 / "visible").mkdir()
    (ds1 / "lwir" / "IMG_0001.png").write_bytes(b"fake lwir 1")
    (ds1 / "visible" / "IMG_0001.png").write_bytes(b"fake visible 1")
    (ds1 / "lwir" / "IMG_0002.png").write_bytes(b"fake lwir 2")
    (ds1 / "visible" / "IMG_0002.png").write_bytes(b"fake visible 2")

    # Dataset 2 inside collection
    ds2 = col1 / "dataset_2"
    ds2.mkdir()
    (ds2 / "lwir").mkdir()
    (ds2 / "visible").mkdir()
    (ds2 / "lwir" / "IMG_0001.png").write_bytes(b"fake lwir 1")
    (ds2 / "visible" / "IMG_0001.png").write_bytes(b"fake visible 1")

    # Standalone dataset (not in collection)
    standalone = workspace / "standalone_dataset"
    standalone.mkdir()
    (standalone / "lwir").mkdir()
    (standalone / "visible").mkdir()
    (standalone / "lwir" / "IMG_0001.png").write_bytes(b"fake lwir")
    (standalone / "visible" / "IMG_0001.png").write_bytes(b"fake visible")

    return workspace


@pytest.fixture
def sample_collection(tmp_path):
    """
    Creates a sample collection with child datasets.
    Structure: collection/dataset/{lwir,visible}/
    """
    collection = tmp_path / "test_collection"
    collection.mkdir()

    # Dataset 1
    ds1 = collection / "dataset_1"
    ds1.mkdir()
    (ds1 / "lwir").mkdir()
    (ds1 / "visible").mkdir()
    (ds1 / "lwir" / "IMG_0001.png").write_bytes(b"fake lwir 1")
    (ds1 / "visible" / "IMG_0001.png").write_bytes(b"fake visible 1")
    (ds1 / "lwir" / "IMG_0002.png").write_bytes(b"fake lwir 2")
    (ds1 / "visible" / "IMG_0002.png").write_bytes(b"fake visible 2")

    # Dataset 2
    ds2 = collection / "dataset_2"
    ds2.mkdir()
    (ds2 / "lwir").mkdir()
    (ds2 / "visible").mkdir()
    (ds2 / "lwir" / "IMG_0001.png").write_bytes(b"fake lwir")
    (ds2 / "visible" / "IMG_0001.png").write_bytes(b"fake visible")

    return collection


@pytest.fixture
def sample_dataset(tmp_path):
    """
    Creates a sample standalone dataset.
    Structure: dataset/{lwir,visible}/
    """
    dataset = tmp_path / "test_dataset"
    dataset.mkdir()
    (dataset / "lwir").mkdir()
    (dataset / "visible").mkdir()
    (dataset / "lwir" / "IMG_0001.png").write_bytes(b"fake lwir 1")
    (dataset / "visible" / "IMG_0001.png").write_bytes(b"fake visible 1")
    (dataset / "lwir" / "IMG_0002.png").write_bytes(b"fake lwir 2")
    (dataset / "visible" / "IMG_0002.png").write_bytes(b"fake visible 2")

    return dataset

