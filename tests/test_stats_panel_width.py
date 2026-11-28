"""The stats panel wraps long lines instead of forcing a wide window."""
import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QApplication

_QAPP = None  # keep a reference: an unreferenced QApplication is collected at once


def test_long_stats_lines_do_not_force_a_wide_window():
    global _QAPP
    if QApplication.instance() is None:
        _QAPP = QApplication([])
    from frontend.widgets.stats_panel import StatsPanel

    panel = StatsPanel()
    # Values as long as those of a collection (child/base names in the max-error lines).
    panel.label_intrinsic_errors.setText(
        "<b>Max per-image error:</b> LWIR max: 0.75 px (25-12-22_11-18/000618); "
        "VISIBLE max: 0.95 px (25-12-17_12-52/000523)"
    )
    panel.label_extrinsic_errors.setText("<b>Stereo max:</b> 7.59 px (25-12-22_11-18/000821)")
    panel.label_calibration_manual.setText("<b>Manual calibration:</b> 435 (both: 125, partial: 191, none: 119)")
    panel.label_calibration_auto.setText(
        "<b>Auto calibration:</b> 283 (both: 125, partial: 158, none: 0, 28 interp)"
    )
    assert panel.minimumSizeHint().width() < 1000


def test_stereo_max_is_shown_in_pixels():
    """The per-pair stereo error is a reprojection error in pixels, not a translation in squares."""
    global _QAPP
    if QApplication.instance() is None:
        _QAPP = QApplication([])
    from frontend.widgets.stats_panel import StatsPanel

    panel = StatsPanel()
    panel._update_extrinsic_errors({"a/000001": 0.4, "b/000002": 7.59})
    assert panel.label_extrinsic_errors.text() == "<b>Stereo max:</b> 7.59 px (b/000002)"
