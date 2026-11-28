"""Configuración compartida de pytest."""
import os

import pytest
from pathlib import Path
import tempfile

# Without a display, Qt aborts the whole run (qFatal) instead of raising, so tests
# that build a QApplication use the offscreen platform unless one is set already.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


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

