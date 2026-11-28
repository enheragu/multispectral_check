"""Tests de actualización de stats y tablas.

ARQUITECTURA (de DESIGN_PHILOSOPHY.md):
- marks: Dict[str, Dict] - base → {reason: str, auto: bool}
- Formato unificado: auto está embebido en cada mark
- Ya no existe auto_marks separado
"""
import pytest

from backend.services.viewer_state import ViewerState


class TestStatsUpdates:
    """Verificar que estadísticas se actualizan correctamente."""

    def test_reason_counts_update_on_mark(self):
        """Contadores de reasons se actualizan al marcar."""
        state = ViewerState()
        state.cache_data["marks"] = {}

        # Inicialmente vacío
        state.rebuild_reason_counts()
        assert state.reason_counts.get("blur", 0) == 0

        # Marcar algunas imágenes (nuevo formato unificado)
        state.cache_data["marks"]["img001"] = {"reason": "blur", "auto": False}
        state.cache_data["marks"]["img002"] = {"reason": "blur", "auto": True}
        state.cache_data["marks"]["img003"] = {"reason": "motion", "auto": False}

        # Rebuild actualiza contadores
        state.rebuild_reason_counts()
        assert state.reason_counts["blur"] == 2
        assert state.reason_counts["motion"] == 1

    def test_auto_marks_embedded_in_marks(self):
        """Auto info está embebido en marks (formato unificado).

        ARQUITECTURA:
        - marks[base] = {reason: str, auto: bool}
        - El campo 'auto' indica si fue auto-detectado
        """
        state = ViewerState()

        # Marcar imágenes con formato unificado
        state.cache_data["marks"]["img001"] = {"reason": "blur", "auto": False}      # Manual
        state.cache_data["marks"]["img002"] = {"reason": "duplicate", "auto": True}  # Auto
        state.cache_data["marks"]["img003"] = {"reason": "duplicate", "auto": True}  # Auto

        state.rebuild_reason_counts()

        # Total = 3
        total_marked = sum(state.reason_counts.values())
        assert total_marked == 3, \
            f"Expected 3 marked images, got {total_marked}"

        # Verificar breakdown por reason
        assert state.reason_counts.get("blur", 0) == 1
        assert state.reason_counts.get("duplicate", 0) == 2

        # Verificar helpers de auto marks
        auto_dups = state.get_auto_marks_for_reason("duplicate")
        assert auto_dups == {"img002", "img003"}, \
            f"Expected auto duplicates, got {auto_dups}"

        auto_blur = state.get_auto_marks_for_reason("blur")
        assert auto_blur == set(), \
            f"Expected no auto blur, got {auto_blur}"

    def test_mark_reason_helpers(self):
        """Helpers para leer marks funcionan correctamente."""
        state = ViewerState()
        state.cache_data["marks"]["img001"] = {"reason": "blur", "auto": True}
        state.cache_data["marks"]["img002"] = {"reason": "motion", "auto": False}

        assert state.get_mark_reason("img001") == "blur"
        assert state.get_mark_reason("img002") == "motion"
        assert state.get_mark_reason("img_nonexistent") is None

        assert state.is_mark_auto("img001") is True
        assert state.is_mark_auto("img002") is False
        assert state.is_mark_auto("img_nonexistent") is False

    def test_calibration_stats_update(self):
        """Estadísticas de calibración se actualizan."""
        state = ViewerState()
        state.cache_data["calibration"] = {}

        # Marcar algunas como calibración (presence = marked, no 'marked' field)
        state.cache_data["calibration"]["base001"] = {}
        state.cache_data["calibration"]["base002"] = {}
        # base003 not present = not marked

        # Contar calibration_marked
        marked_count = len(state.calibration_marked)
        assert marked_count == 2, \
            f"Expected 2 calibration marked, got {marked_count}"

    def test_calibration_auto_manual_counts(self):
        """Auto vs manual calibration counts work correctly."""
        state = ViewerState()
        state.cache_data["calibration"] = {}

        # Add auto calibration images (presence = marked, auto flag for stats)
        state.cache_data["calibration"]["base001"] = {"auto": True}
        state.cache_data["calibration"]["base002"] = {"auto": True}
        # Add manual calibration images
        state.cache_data["calibration"]["base003"] = {"auto": False}
        state.cache_data["calibration"]["base004"] = {}  # Default to manual (auto=False)
        # base005 not present = not marked (won't count even if it would have auto=True)

        assert state.calibration_count_auto == 2, \
            f"Expected 2 auto, got {state.calibration_count_auto}"
        assert state.calibration_count_manual == 2, \
            f"Expected 2 manual, got {state.calibration_count_manual}"
        assert len(state.calibration_marked) == 4, \
            f"Expected 4 total marked, got {len(state.calibration_marked)}"
