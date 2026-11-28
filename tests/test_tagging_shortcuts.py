"""Tests de shortcuts de tagging.

REQUISITOS (de GUI_FUNCTIONALITIES.md):
Tag shortcuts (quick keys):
- Ctrl+Shift+I: Missing pair
- Ctrl+Shift+D: Duplicate
- Ctrl+Shift+B: Blurry
- Ctrl+Shift+M: Motion blur
- Ctrl+Shift+S: Sync error
- Ctrl+Shift+P: Pattern match
- Del/supr: User marked

Estos shortcuts deben coincidir con REASON_SHORTCUTS en reasons.py
"""
import pytest

from common.reasons import (
    REASON_USER,
    REASON_DUPLICATE,
    REASON_BLURRY,
    REASON_MOTION,
    REASON_SYNC,
    REASON_MISSING_PAIR,
    REASON_PATTERN,
    REASON_SHORTCUTS,
    REASON_CHOICES,
    AUTO_REASONS,
)


class TestReasonConstants:
    """Verificar que las constantes de razones están bien definidas."""

    def test_all_reasons_have_labels(self):
        """Todas las razones tienen etiquetas definidas en REASON_CHOICES."""
        reasons_with_labels = {reason for reason, _ in REASON_CHOICES}

        expected = {
            REASON_USER,
            REASON_DUPLICATE,
            REASON_BLURRY,
            REASON_MOTION,
            REASON_SYNC,
            REASON_MISSING_PAIR,
            REASON_PATTERN,
        }

        assert expected <= reasons_with_labels, \
            f"Faltan razones en REASON_CHOICES: {expected - reasons_with_labels}"

    def test_auto_reasons_are_subset(self):
        """AUTO_REASONS debe ser subset de todas las razones."""
        all_reasons = {reason for reason, _ in REASON_CHOICES}
        auto_set = set(AUTO_REASONS)

        assert auto_set <= all_reasons, \
            f"AUTO_REASONS tiene razones no definidas: {auto_set - all_reasons}"

    def test_user_marked_not_in_auto_reasons(self):
        """REASON_USER (manual) NO debe estar en AUTO_REASONS."""
        assert REASON_USER not in AUTO_REASONS, \
            "user_marked es manual, no debe estar en AUTO_REASONS"


class TestShortcuts:
    """Verificar que shortcuts coinciden con documentación."""

    def test_user_marked_shortcut(self):
        """Del debe ser shortcut para user_marked."""
        assert REASON_SHORTCUTS.get(REASON_USER) == "Del", \
            f"REASON_USER shortcut debe ser 'Del', got: {REASON_SHORTCUTS.get(REASON_USER)}"

    def test_duplicate_shortcut(self):
        """Ctrl+Shift+D debe ser shortcut para duplicate."""
        assert REASON_SHORTCUTS.get(REASON_DUPLICATE) == "Ctrl+Shift+D", \
            f"REASON_DUPLICATE shortcut debe ser 'Ctrl+Shift+D'"

    def test_blurry_shortcut(self):
        """Ctrl+Shift+B debe ser shortcut para blurry."""
        assert REASON_SHORTCUTS.get(REASON_BLURRY) == "Ctrl+Shift+B", \
            f"REASON_BLURRY shortcut debe ser 'Ctrl+Shift+B'"

    def test_motion_shortcut(self):
        """Ctrl+Shift+M debe ser shortcut para motion."""
        assert REASON_SHORTCUTS.get(REASON_MOTION) == "Ctrl+Shift+M", \
            f"REASON_MOTION shortcut debe ser 'Ctrl+Shift+M'"

    def test_sync_shortcut(self):
        """Ctrl+Shift+S debe ser shortcut para sync_error."""
        assert REASON_SHORTCUTS.get(REASON_SYNC) == "Ctrl+Shift+S", \
            f"REASON_SYNC shortcut debe ser 'Ctrl+Shift+S'"

    def test_pattern_shortcut(self):
        """Ctrl+Shift+P debe ser shortcut para pattern match."""
        assert REASON_SHORTCUTS.get(REASON_PATTERN) == "Ctrl+Shift+P", \
            f"REASON_PATTERN shortcut debe ser 'Ctrl+Shift+P'"

    def test_missing_pair_has_no_shortcut(self):
        """missing_pair no tiene shortcut (es auto-detectado)."""
        # Missing pair es siempre auto-detectado, no se marca manualmente
        assert REASON_SHORTCUTS.get(REASON_MISSING_PAIR) is None, \
            "missing_pair no debe tener shortcut manual"

