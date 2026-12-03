"""Dialog asked before "Run labelling on dataset…": what the open dataset or collection
already has (plan_autolabel), and which of its images to detect on (the run's scope)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

from PyQt6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from backend.services.dataset_lock import LockSkip
from backend.services.labels.autolabel_runner import TargetPlan
from backend.services.labels.label_types import RUN_SCOPES
from common.ui_messages import dataset_display_name, dataset_skip_reason


def _skip_text(skip: LockSkip) -> str:
    """Why the run skips a dataset, with its holder when known."""
    reason = dataset_skip_reason(skip.refusal.value)
    return f"{reason} ({skip.holder.describe()})" if skip.holder else reason


class AutolabelDialog(QDialog):
    """Shows the plan of a run and lets the person pick its scope (one of RUN_SCOPES)."""

    def __init__(self, parent: Optional[QWidget], plans: Sequence[TargetPlan], channel: str,
                 model_name: str, root: Optional[Path] = None) -> None:
        """*root* is the dataset or collection the run is on: datasets are named under it."""
        super().__init__(parent)
        self.setWindowTitle("Run labelling on dataset")
        layout = QVBoxLayout(self)

        # The run skips the datasets it cannot lock: they are listed apart, with why.
        active = [plan for plan in plans if plan.locked_out is None]
        locked_out = [plan for plan in plans if plan.locked_out is not None]
        total = sum(plan.total for plan in active)
        suggested = sum(plan.with_suggestions for plan in active)
        outdated = sum(plan.outdated for plan in active)
        lines = [f"Detect on the {channel} channel with {model_name}.", ""]
        if len(plans) > 1:
            lines.append(f"Datasets: {len(active)}")
        lines += [
            f"Images: {total}",
            f"With suggestions: {suggested} ({outdated} from another model or schema)",
            f"With labels: {sum(plan.labelled for plan in active)}",
        ]
        if locked_out:
            lines += ["", "Skipped:"]
            lines += [f"  {dataset_display_name(plan.ref.path, root)}: {_skip_text(plan.locked_out)}"
                      for plan in locked_out]
        layout.addWidget(QLabel("\n".join(lines)))

        counts: Dict[str, int] = {"missing": total - suggested, "outdated": outdated, "all": total}
        texts = {
            "missing": f"Images without suggestions ({counts['missing']})",
            "outdated": f"Images with suggestions from another model or schema ({counts['outdated']})",
            "all": f"Every image ({counts['all']}): replaces the suggestions waiting for review",
        }
        self._scopes = QButtonGroup(self)
        for index, scope in enumerate(RUN_SCOPES):
            button = QRadioButton(texts[scope])
            button.setEnabled(counts[scope] > 0)
            self._scopes.addButton(button, index)
            layout.addWidget(button)
        first = next((index for index, scope in enumerate(RUN_SCOPES) if counts[scope] > 0), None)
        if first is not None:
            self._scopes.button(first).setChecked(True)

        self._forget_rejected = QCheckBox("Propose again the boxes rejected in earlier runs "
                                          "(and the ones saved with another class)")
        layout.addWidget(self._forget_rejected)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        run_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        run_button.setText("Run")
        run_button.setEnabled(first is not None)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def choice(self) -> Tuple[str, bool]:
        """The scope picked, and whether to forget what was reviewed in earlier runs (the
        rejections and the suggestions saved with another class)."""
        return RUN_SCOPES[self._scopes.checkedId()], self._forget_rejected.isChecked()

    @classmethod
    def ask(cls, parent: Optional[QWidget], plans: Sequence[TargetPlan], channel: str,
            model_name: str, root: Optional[Path] = None) -> Optional[Tuple[str, bool]]:
        """(scope, forget_rejected) of the run, or None when the person cancels."""
        dialog = cls(parent, plans, channel, model_name, root)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return dialog.choice()
