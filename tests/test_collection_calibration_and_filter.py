"""With a collection open (session.loader is None), the paths that once needed a dataset loader
work through session.image_source (real ImageViewer, offscreen).

- A calibration candidate marked in a collection is queued and its chessboard detection runs.
- The filter finds the first matching pair of a collection, and falls back to 'All images'
  when nothing matches.
- Restore from trash is enabled and counts the trash of every child dataset.
- Import calibration data applies the file to the collection's session.
"""

import pytest
import yaml

pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QApplication, QFileDialog

import viewer_harness as vh
from backend.services.calibration.calibration_resolver import CalibrationSource
from backend.services.filter_modes import FILTER_ALL, FILTER_DELETE_BLURRY
from common.reasons import REASON_BLURRY


@pytest.fixture
def viewer(tmp_path, monkeypatch):
    vh.isolate_app_home(tmp_path, monkeypatch)
    col = tmp_path / "ws" / "col"
    vh.make_dataset(col / "dsA", ["a1", "a2"])
    vh.make_dataset(col / "dsB", ["b1", "b2", "b3"])
    vh.prepare_dataset(col / "dsB", {"b3": REASON_BLURRY}, trash=["b3"])
    view = vh.open_viewer(monkeypatch, col.parent)
    view._load_collection(col)
    assert view.session.loader is None and view.session.collection is not None
    yield view
    vh.close_viewer(view)


def test_a_calibration_candidate_of_a_collection_is_queued_and_detected(viewer):
    base = "dsB/b1"
    assert viewer.dataset_actions.set_calibration_candidate(base, True)
    assert viewer.calibration_queue._pending == {base}  # the validator accepted it

    viewer.calibration_queue.flush()

    def detected() -> bool:
        QApplication.processEvents()
        return bool(viewer.state.get_calibration_results(base))

    vh.wait_until(detected)
    # Blank test images hold no chessboard: each channel is recorded as not found
    assert viewer.state.get_calibration_results(base) == {"lwir": False, "visible": False}


def test_the_filter_finds_the_first_match_of_a_collection(viewer):
    bases = viewer.session.get_all_bases()
    assert viewer.state.set_mark_reason("dsB/b2", REASON_BLURRY, REASON_BLURRY)
    filters = viewer.filter_controller

    filters.filter_mode = FILTER_DELETE_BLURRY
    assert filters.get_first_matching_index() == bases.index("dsB/b2")
    assert filters.reconcile_filter_state() == bases.index("dsB/b2")

    viewer.state.set_mark_reason("dsB/b2", None, REASON_BLURRY)
    assert filters.reconcile_filter_state() is None
    assert filters.filter_mode == FILTER_ALL  # nothing matches any more


def test_restore_is_enabled_and_counts_the_trash_of_every_child(viewer):
    action = viewer.ui.action_restore_images
    assert viewer.session.count_trash_pairs() == 1
    assert action.isEnabled()
    assert action.text().endswith("(1)")


def test_import_calibration_applies_to_a_collection(viewer, monkeypatch, tmp_path):
    camera = {"camera_matrix": [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]],
              "distortion": [0.0, 0.0, 0.0, 0.0, 0.0], "image_size": [640, 480]}
    path = tmp_path / "calib.yaml"
    path.write_text(yaml.safe_dump({"channels": {"lwir": camera, "visible": camera},
                                    "extrinsic": {"rotation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                                                  "translation": [0.1, 0.0, 0.0]}}), encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *args, **kwargs: (str(path), "")))

    viewer.ui.action_import_calibration.trigger()

    assert viewer.session.loaded_calibration.resolution.source is CalibrationSource.IMPORTED
    assert viewer.session.calibration_matrices("lwir") == camera
    assert viewer._status_calibration_label.text() == "Calibration: imported for this session from calib.yaml"
