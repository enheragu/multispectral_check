"""The parallax fine-tuning (Shift+WASD) is a global preference: it is kept while the calibration
stays the same and dropped (back to the plane at the reference depth alone) when a dataset with a
different calibration is loaded."""
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("PyQt6")


class _Prefs:
    def __init__(self):
        self.values = {}

    def get_preference(self, key, default=None):
        return self.values.get(key, default)

    def set_preference(self, key, value):
        self.values[key] = value


def _viewer(translation, align_mode="disabled"):
    from backend.services.calibration.calibration_resolver import (CalibrationResolution,
                                                                   CalibrationSource, LoadedCalibration)
    from backend.services.dataset_session import DatasetSession
    from frontend.image_viewer import ImageViewer

    class _Session:  # the session's calibration accessors over a stub loaded_calibration
        calibration_matrices = DatasetSession.calibration_matrices
        calibration_extrinsic = DatasetSession.calibration_extrinsic

        def __init__(self):
            self.cache_service = prefs
            self.loaded_calibration = None

    prefs = _Prefs()
    applied = []
    v = SimpleNamespace(
        session=_Session(),
        overlay_orchestrator=SimpleNamespace(set_parallax_offset=lambda h, vv: applied.append((h, vv))),
        invalidate_overlay_cache=lambda *a: None,
        _align_mode=align_mode,
        _parallax_offset_h=0.0,
        _parallax_offset_v=0.0,
        applied=applied,
    )
    v._resolve_square_size_mm = lambda ask: 60.0
    v._parallax_calibration_key = lambda: ImageViewer._parallax_calibration_key(v)
    v._remember_parallax_calibration = lambda: ImageViewer._remember_parallax_calibration(v)
    v._set_parallax_offset = lambda h, vv, source: ImageViewer._set_parallax_offset(v, h, vv, source)
    v.sync = lambda: ImageViewer._sync_parallax_with_calibration(v)

    def _fine_tune(h, vv):  # what Shift+WASD leaves behind
        v._set_parallax_offset(h, vv, "gui_finetuned")
        v._remember_parallax_calibration()

    v.fine_tune = _fine_tune
    v.load = lambda t: setattr(v.session, "loaded_calibration", LoadedCalibration(
        resolution=CalibrationResolution(Path("ds"), CalibrationSource.OWN),
        matrices={"visible": {"camera_matrix": [[3600, 0, 800], [0, 3600, 600], [0, 0, 1]]}},
        extrinsic={"translation": t}, pattern_size=None, square_size=None, image_size={}, file_metadata={},
    ))
    v.load(translation)
    return v, prefs


def test_fine_tuning_is_kept_while_the_calibration_is_the_same():
    v, prefs = _viewer([0.5, 0.0, 0.3], align_mode="fov_focus")
    v.sync()                      # first time with this calibration: no fine-tuning
    assert (v._parallax_offset_h, v._parallax_offset_v) == (0.0, 0.0)
    v.fine_tune(3.0, -1.0)
    v.sync()                      # same calibration (e.g. another dataset sharing it)
    assert (v._parallax_offset_h, v._parallax_offset_v) == (3.0, -1.0)
    assert prefs.values["parallax_source"] == "gui_finetuned"


def test_a_different_calibration_drops_the_fine_tuning():
    v, prefs = _viewer([0.5, 0.0, 0.3], align_mode="fov_focus")
    v.sync()
    v.fine_tune(3.0, -1.0)
    v.load([0.9, 0.1, 0.2])       # dataset with another stereo calibration
    v.sync()
    assert (v._parallax_offset_h, v._parallax_offset_v) == (0.0, 0.0)
    assert v.applied[-1] == (0.0, 0.0)
    assert (prefs.values["parallax_offset_h"], prefs.values["parallax_source"]) == (0.0, "auto")


def test_no_stereo_calibration_leaves_the_fine_tuning_alone():
    v, prefs = _viewer([0.5, 0.0, 0.3], align_mode="fov_focus")
    v.session.loaded_calibration = None
    v._parallax_offset_h = 7.0
    v.sync()
    assert v._parallax_offset_h == 7.0 and not v.applied
