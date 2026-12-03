"""LabelReportDialog (offscreen): the Review panel built from the summary's review counts,
in the dialog and in the PDF, and the refresh callback given at construction."""
import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QApplication, QLabel, QPushButton, QWidget  # noqa: E402

from frontend.widgets.label_report_dialog import LabelReportDialog  # noqa: E402


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def _summary(review=None, manual=2):
    summary = {
        "total_annotations": manual + 1,
        "images_labeled": {"visible": 2, "lwir": 0},
        "by_channel": {"visible": manual + 1, "lwir": 0},
        "by_source": {"reviewed": 1, "manual": manual},
        "by_class": {"1": {"name": "person", "total": manual + 1,
                           "by_source": {"reviewed": 1, "manual": manual},
                           "by_channel": {"visible": manual + 1, "lwir": 0}, "attributes": {}}},
    }
    if review is not None:
        summary["review"] = {"by_class": review}
    return summary


def _review_cells(dialog):
    """Texts of the Review panel, row by row (None when the dialog has no such panel)."""
    panel = dialog.findChild(QWidget, "label_review_panel")
    if panel is None:
        return None
    grid = panel.layout().itemAt(0).layout()
    return [[grid.itemAtPosition(r, c).widget().text() for c in range(grid.columnCount())]
            for r in range(grid.rowCount())]


def _refresh_button(dialog) -> QPushButton:
    return next(b for b in dialog.findChildren(QPushButton) if b.text() == "Refresh")


def test_the_review_panel_shows_counts_per_class_and_the_acceptance_rate(app):
    review = {"1": {"pending": 4, "accepted": 2, "edited": 1, "rejected": 1, "covered": 3},
              "2": {"pending": 1}}
    dialog = LabelReportDialog(summary=_summary(review), title="Label report: ds")

    header, person, car, total = _review_cells(dialog)
    assert header == ["Class", "Pending", "Accepted", "Edited", "Rejected", "Reclassified", "Covered",
                      "Manual", "Acceptance"]
    # acceptance = (accepted + edited) / (accepted + edited + rejected + reclassified) = 3 / 4
    assert person == ["1: person", "4", "2", "1", "1", "0", "3", "2", "75%"]
    # A class with suggestions but no labels: named by its id, no decision yet
    assert car == ["2", "1", "0", "0", "0", "0", "0", "0", "—"]
    assert total == ["Total", "5", "2", "1", "1", "0", "3", "2", "75%"]


def test_a_suggestion_saved_with_another_class_counts_as_wrong_for_the_suggested_class(app):
    """Reclassified suggestions (accepted or edited, then their label got another class) are
    not accepted: they lower the acceptance rate like a rejection."""
    review = {"1": {"accepted": 2, "edited": 1, "rejected": 1, "reclassified": 2}}

    _, person, total = _review_cells(LabelReportDialog(summary=_summary(review)))

    # acceptance = 3 / (3 + 1 + 2)
    assert person == ["1: person", "0", "2", "1", "1", "2", "0", "2", "50%"]
    assert total[-1] == "50%"


def test_the_pdf_includes_the_review_section(app):
    dialog = LabelReportDialog(summary=_summary({"1": {"accepted": 1, "rejected": 1}}))

    html = dialog._build_pdf_html()

    assert "<h3>Review</h3>" in html
    assert "1: person" in html and "50%" in html


@pytest.mark.parametrize("review", [None, {}])
def test_a_summary_without_review_counts_has_no_review_panel(app, review):
    dialog = LabelReportDialog(summary=_summary(review))

    assert _review_cells(dialog) is None
    assert "Review" not in dialog._build_pdf_html()
    assert dialog.findChild(QWidget, "label_overview_panel") is not None


def test_suggestions_without_labels_still_show_the_review_panel(app):
    summary = {"total_annotations": 0, "review": {"by_class": {"1": {"pending": 2}}}}
    dialog = LabelReportDialog(summary=summary)

    texts = [label.text() for label in dialog.findChildren(QLabel)]
    assert "No labels found." in texts
    assert _review_cells(dialog)[1] == ["1", "2", "0", "0", "0", "0", "0", "0", "—"]


def test_refresh_shows_the_summary_the_constructor_callback_gives(app):
    calls = []

    def refreshed():
        calls.append(True)
        return _summary({"1": {"pending": 7}})

    dialog = LabelReportDialog(summary=_summary(), refresh_summary=refreshed)
    assert _review_cells(dialog) is None

    _refresh_button(dialog).click()

    assert calls == [True]
    assert _review_cells(dialog)[1][:2] == ["1: person", "7"]


def test_without_a_refresh_callback_the_refresh_button_is_disabled(app):
    dialog = LabelReportDialog(summary=_summary())

    assert not _refresh_button(dialog).isEnabled()


def test_classes_drawn_by_hand_but_never_suggested_are_listed_and_named(app):
    """A class the detector never proposed shows with its manual labels, so the total's
    Manual is every label drawn by hand; a suggested class without labels takes its name
    from class_names."""
    summary = _summary({"2": {"pending": 3}}, manual=2)
    summary["class_names"] = {"1": "person", "2": "car"}

    header, car, person, total = _review_cells(LabelReportDialog(summary=summary))

    assert car == ["2: car", "3", "0", "0", "0", "0", "0", "0", "—"]
    assert person == ["1: person", "0", "0", "0", "0", "0", "0", "2", "—"]
    assert total[0] == "Total" and total[7] == str(summary["by_source"]["manual"])
