"""Regression anchor for the extrinsic value helpers shared by the calibration
report dialog's interactive panel and its PDF export.

The interactive panel (`_extrinsic_group`, QLabel-based) and the PDF builder
(`_build_extrinsic_html_rows`, HTML-based) used to each recompute square-size,
translation, baseline and Euler values inline. Those computations were extracted
into pure helpers so both paths agree; these tests lock the helpers' behaviour and
that the HTML path (which is Qt-free — returns a string, touches no widgets) is
consistent with them. The square size comes from effective_square_size_mm (tested in
test_calibration_resolver); the dialog keeps it in metres as `_square_size_m`.

The helpers only read `self._square_size_m` / `self.extrinsic` and call other pure
`_format_*` methods, so we exercise them on an uninitialised instance (`__new__`)
without building the dialog or needing a QApplication.
"""
import pytest

pytest.importorskip("PyQt6")

from frontend.widgets.calibration_check_dialog import CalibrationCheckDialog

# Identity rotation → roll/pitch/yaw all 0°. Translation of 2 pattern squares in X.
IDENTITY = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _dialog(extrinsic=None, square_size_m=None):
    d = CalibrationCheckDialog.__new__(CalibrationCheckDialog)
    d.extrinsic = extrinsic or {}
    d._square_size_m = square_size_m  # effective_square_size_mm, in metres (test_calibration_resolver)
    return d


# --- translation / baseline text ------------------------------------------

def test_translation_text_meters_when_square_size_known():
    txt = _dialog(square_size_m=0.1)._extrinsic_translation_text([2.0, 0.0, 0.0], 0.1)
    assert "(m)" in txt and "0.2000" in txt


def test_translation_text_squares_when_unknown():
    txt = _dialog()._extrinsic_translation_text([2.0, 0.0, 0.0], None)
    assert "pattern squares" in txt


def test_baseline_text_variants():
    d = _dialog()
    assert d._extrinsic_baseline_text(2.0, 0.1) == "0.2000 m"
    assert d._extrinsic_baseline_text(2.0, None) == "2.0000 squares"
    assert d._extrinsic_baseline_text(None, 0.1) == "—"


# --- euler ------------------------------------------------------------------

def test_euler_text_identity_is_zero():
    import re
    txt = _dialog()._euler_text(IDENTITY)
    assert txt is not None
    assert txt.startswith("roll ") and "pitch " in txt and "yaw " in txt
    # All three angles are (signed) zero for the identity rotation.
    angles = [abs(float(n)) for n in re.findall(r"(-?\d+\.\d+)°", txt)]
    assert angles == pytest.approx([0.0, 0.0, 0.0])


def test_euler_text_none_on_bad_rotation():
    assert _dialog()._euler_text(None) is None
    assert _dialog()._euler_text([[1.0]]) is None  # malformed → decomposition fails


# --- HTML path consistency (Qt-free string builder) ------------------------

def test_html_rows_not_available_without_transform():
    html = _dialog(extrinsic={})._build_extrinsic_html_rows()
    assert "Not available" in html


def test_html_rows_reflect_helpers():
    ext = {
        "translation": [2.0, 0.0, 0.0],
        "rotation": IDENTITY,
        "baseline": 2.0,
        "samples": 12,
        "rejected_views": [1, 2],
        "reprojection_error": 0.1234,
    }
    d = _dialog(extrinsic=ext, square_size_m=0.1)
    html = d._build_extrinsic_html_rows()
    # Baseline / translation rendered in meters (square size = 0.1 m)
    assert "0.2000 m" in html
    # Euler identity → zeros
    assert "roll 0.00°" in html
    # PDF summary includes the rejected count (panel intentionally omits it)
    assert "12 used" in html and "2 rejected" in html
    assert "RMS error: 0.1234 px" in html
