"""The parallax is a global preference: fine-tuning is kept while the calibration stays the same,
and it is recomputed when a dataset with a different calibration is loaded."""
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
    from frontend.image_viewer import ImageViewer

    prefs = _Prefs()
    v = SimpleNamespace(
        state=SimpleNamespace(cache_data={}),
        session=SimpleNamespace(cache_service=prefs),
        overlay_orchestrator=SimpleNamespace(set_parallax_correction=lambda h, vv: None),
        invalidate_overlay_cache=lambda *a: None,
        _align_mode=align_mode,
        _parallax_h=0.0,
        _parallax_v=0.0,
        auto_calls=0,
    )
    v._resolve_square_size_mm = lambda ask: 60.0
    v._parallax_calibration_key = lambda: ImageViewer._parallax_calibration_key(v)
    v._remember_parallax_calibration = lambda: ImageViewer._remember_parallax_calibration(v)
    v.sync = lambda: ImageViewer._sync_parallax_with_calibration(v)

    def _auto():  # stands in for the real auto-compute: sets a value and remembers the calibration
        v.auto_calls += 1
        v._parallax_h, v._parallax_v = 12.0, -1.0
        v._remember_parallax_calibration()

    v._try_auto_parallax = _auto
    v.load = lambda t: v.state.cache_data.update({
        "_extrinsic": {"translation": t},
        "_matrices": {"visible": {"camera_matrix": [[3600, 0, 800], [0, 3600, 600], [0, 0, 1]]}},
    })
    v.load(translation)
    return v, prefs


def test_fine_tuning_is_kept_while_the_calibration_is_the_same():
    v, prefs = _viewer([0.5, 0.0, 0.3], align_mode="fov_focus")
    v.sync()                      # first time with this calibration: automatic value
    assert v.auto_calls == 1 and (v._parallax_h, v._parallax_v) == (12.0, -1.0)
    v._parallax_h = 15.0          # user fine-tunes (Shift+D x3)
    v._remember_parallax_calibration()
    v.sync()                      # same calibration (e.g. another dataset sharing it)
    assert v.auto_calls == 1 and v._parallax_h == 15.0


def test_a_different_calibration_recomputes_the_parallax():
    v, prefs = _viewer([0.5, 0.0, 0.3], align_mode="fov_focus")
    v.sync()
    v._parallax_h = 15.0
    v._remember_parallax_calibration()
    v.load([0.9, 0.1, 0.2])       # dataset with another stereo calibration
    v.sync()
    assert v.auto_calls == 2 and (v._parallax_h, v._parallax_v) == (12.0, -1.0)


def test_with_alignment_off_the_parallax_resets_and_waits():
    v, prefs = _viewer([0.5, 0.0, 0.3], align_mode="disabled")
    prefs.values.update(parallax_h=15.0, parallax_calibration_key="another calibration")
    v._parallax_h = 15.0
    v.sync()
    # Reset to 0 so turning alignment on computes the value for this calibration.
    assert v.auto_calls == 0 and v._parallax_h == 0.0 and prefs.values["parallax_h"] == 0.0


def test_no_stereo_calibration_leaves_the_parallax_alone():
    v, prefs = _viewer([0.5, 0.0, 0.3], align_mode="fov_focus")
    v.state.cache_data.clear()
    v._parallax_h = 7.0
    v.sync()
    assert v.auto_calls == 0 and v._parallax_h == 7.0
