"""Regression anchor for the extrinsic value helpers shared by the calibration
report dialog's interactive panel and its PDF export.

The interactive panel (`_extrinsic_group`, QLabel-based) and the PDF builder
(`_build_extrinsic_html_rows`, HTML-based) used to each recompute square-size,
translation, baseline and Euler values inline. Those computations were extracted
into pure helpers so both paths agree; these tests lock the helpers' behaviour and
that the HTML path (which is Qt-free — returns a string, touches no widgets) is
consistent with them.

The helpers only read `self.file_metadata` / `self.extrinsic` and call other pure
`_format_*` methods, so we exercise them on an uninitialised instance (`__new__`)
without building the dialog or needing a QApplication.
"""
import pytest

pytest.importorskip("PyQt6")

from frontend.widgets.calibration_check_dialog import CalibrationCheckDialog

# Identity rotation → roll/pitch/yaw all 0°. Translation of 2 pattern squares in X.
IDENTITY = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _dialog(extrinsic=None, square_size=None):
    d = CalibrationCheckDialog.__new__(CalibrationCheckDialog)
    d.extrinsic = extrinsic or {}
    d.file_metadata = {"square_size": square_size} if square_size is not None else {}
    return d


# --- _resolve_square_size_m ------------------------------------------------

def test_square_size_mm_dict():
    assert _dialog(square_size={"value": 30, "unit": "mm"})._resolve_square_size_m() == pytest.approx(0.030)


def test_square_size_cm_dict():
    assert _dialog(square_size={"value": 3, "unit": "cm"})._resolve_square_size_m() == pytest.approx(0.030)


def test_square_size_m_dict():
    assert _dialog(square_size={"value": 0.03, "unit": "m"})._resolve_square_size_m() == pytest.approx(0.030)


def test_square_size_bare_number_assumed_mm():
    assert _dialog(square_size=25)._resolve_square_size_m() == pytest.approx(0.025)


def test_square_size_missing_is_none():
    assert _dialog()._resolve_square_size_m() is None
    assert _dialog(square_size={"unit": "mm"})._resolve_square_size_m() is None  # no value


# --- translation / baseline text ------------------------------------------

def test_translation_text_meters_when_square_size_known():
    txt = _dialog(square_size={"value": 100, "unit": "mm"})._extrinsic_translation_text([2.0, 0.0, 0.0], 0.1)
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
    d = _dialog(extrinsic=ext, square_size={"value": 100, "unit": "mm"})
    html = d._build_extrinsic_html_rows()
    # Baseline / translation rendered in meters (square size = 0.1 m)
    assert "0.2000 m" in html
    # Euler identity → zeros
    assert "roll 0.00°" in html
    # PDF summary includes the rejected count (panel intentionally omits it)
    assert "12 used" in html and "2 rejected" in html
    assert "RMS error: 0.1234 px" in html
