"""Corner files belong to one dataset: <dataset>/calibration/<local base>.yaml.

calibration_corners_io never guesses whether a folder is a collection: collection bases are
resolved to their child dataset by DatasetSession (Collection.resolve) and the calibration
report walks the datasets with open_datasets. A labelled dataset (labels/{lwir,visible}) is a
dataset, so its corners are listed and its report has quads.
"""
from pathlib import Path

import pytest

from backend.services.cache_writer import write_cache_payload
from backend.services.calibration.calibration_report_cache import (compute_report_data,
                                                                    load_report_cache,
                                                                    save_report_cache)
from backend.services.calibration_corners_io import (delete_corners, get_corners_file,
                                                     list_images_with_corners, load_corners,
                                                     load_corners_for_dataset, save_corners)
from backend.services.dataset_session import DatasetSession
from backend.services.labels.label_storage import LabelStorage
from backend.services.labels.label_types import Annotation, AnnotationSource
from config import get_config
from viewer_harness import isolate_app_home, make_dataset

PATTERN = (7, 7)
# calibration_report_cache.cache_key of an intrinsic-only calibration (with its corner files' digest)
KEY = ("intrinsic-sha256", None, "corner-files-digest")


@pytest.fixture
def home(tmp_path, monkeypatch):
    isolate_app_home(tmp_path, monkeypatch)


def _board(offset: float = 0.0):
    """Normalised corners of a 7x7 board, row-major, shifted by offset."""
    cols, rows = PATTERN
    return [[0.2 + offset + 0.05 * c, 0.2 + 0.05 * r] for r in range(rows) for c in range(cols)]


def _corners(offset: float = 0.0):
    return {"lwir": _board(offset), "visible": _board(offset + 0.01)}


def _label(ds: Path, base: str) -> None:
    storage = LabelStorage(ds)
    for channel in ("visible", "lwir"):
        storage.add(channel, base, Annotation("1", (0.5, 0.5, 0.1, 0.1), AnnotationSource.MANUAL))


@pytest.mark.parametrize("base", ["b1", "seq1/b1"])
def test_round_trip_for_flat_and_nested_bases(tmp_path, base):
    ds = make_dataset(tmp_path / "ds", [base])
    corners = _corners()

    save_corners(ds, base, corners)

    assert get_corners_file(ds, base) == ds / get_config().calibration_corners_dir / f"{base}.yaml"
    assert get_corners_file(ds, base).is_file()
    assert list_images_with_corners(ds) == [base]
    assert load_corners(ds, base) == corners
    assert load_corners_for_dataset(ds) == {base: corners}

    delete_corners(ds, base)
    assert list_images_with_corners(ds) == []


def test_a_labelled_dataset_lists_its_corners(tmp_path):
    ds = make_dataset(tmp_path / "ds", ["b1", "b2"])
    _label(ds, "b1")
    assert (ds / "labels" / "lwir").is_dir() and (ds / "labels" / "visible").is_dir()

    save_corners(ds, "b2", _corners())

    assert list_images_with_corners(ds) == ["b2"]  # used to be [] (labels/ looked like a child)
    assert list(load_corners_for_dataset(ds)) == ["b2"]


def test_collection_corners_go_to_the_resolved_child(tmp_path, home):
    col = tmp_path / "col"
    make_dataset(col / "a" / "b", ["x", "seq1/y"])
    make_dataset(col / "c", ["c1"])
    session = DatasetSession()
    assert session.load_collection(col)

    for base in ("a/b/x", "a/b/seq1/y", "c/c1"):
        session.set_corners(base, _corners())
    session.distribute_to_children()  # collections flush corners to their children

    calib = get_config().calibration_corners_dir
    assert (col / "a" / "b" / calib / "x.yaml").is_file()
    assert (col / "a" / "b" / calib / "seq1" / "y.yaml").is_file()
    assert (col / "c" / calib / "c1.yaml").is_file()
    assert not (col / calib).exists()

    reopened = DatasetSession()
    assert reopened.load_collection(col)
    assert reopened.get_corners("a/b/seq1/y") == _corners()
    reopened.delete_corners("a/b/seq1/y")
    assert (col / "a" / "b" / calib / "seq1" / "y.yaml").exists()  # it goes with the save
    reopened.distribute_to_children()
    assert not (col / "a" / "b" / calib / "seq1" / "y.yaml").exists()


def test_nested_corner_file_makes_a_calibration_candidate(tmp_path, home):
    ds = make_dataset(tmp_path / "ds", ["b1", "seq1/b2"])
    session = DatasetSession()
    assert session.load(ds)
    session.set_corners("seq1/b2", _corners())
    write_cache_payload(session.snapshot_cache_payload())  # the corner file follows the save
    assert (ds / get_config().calibration_corners_dir / "seq1" / "b2.yaml").is_file()

    reopened = DatasetSession()
    assert reopened.load(ds)
    assert reopened.state.calibration_marked == {"seq1/b2"}
    assert reopened.get_corners("seq1/b2") == _corners()


def _metadata():
    return {"pattern_size": list(PATTERN), "updated_at": "2026-12-01T10:00:00+00:00"}


def test_report_cache_of_a_labelled_dataset_has_quads(tmp_path):
    ds = make_dataset(tmp_path / "ds", ["b1", "b2"])
    _label(ds, "b1")
    save_corners(ds, "b1", _corners())
    save_corners(ds, "b2", _corners(0.1))

    save_report_cache(ds, KEY, compute_report_data(ds, matrices={}, file_metadata=_metadata()))

    data = load_report_cache(ds, KEY)
    assert data is not None
    assert len(data["lwir_quads"]) == 2 and len(data["vis_quads"]) == 2
    assert (ds / get_config().calibration_report_cache_filename).is_file()


def test_report_cache_of_a_collection_reads_every_child(tmp_path):
    col = tmp_path / "col"
    make_dataset(col / "a" / "b", ["x"])
    make_dataset(col / "c", ["x"])  # same local base in two children: both count
    save_corners(col / "a" / "b", "x", _corners())
    save_corners(col / "c", "x", _corners(0.1))

    save_report_cache(col, KEY, compute_report_data(col, matrices={}, file_metadata=_metadata()))

    data = load_report_cache(col, KEY)
    assert data is not None
    assert len(data["lwir_quads"]) == 2
