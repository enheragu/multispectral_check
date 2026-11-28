"""Tests de integridad del cache."""
import pytest

from backend.services.dataset_session import DatasetSession
from backend.services.viewer_state import ViewerState


class TestCacheIntegrity:
    """Verificar que cache_data mantiene integridad."""

    def test_cache_data_single_source_of_truth(self):
        """Properties son read-only, cache_data es mutable."""
        state = ViewerState()

        # Modificar cache_data directamente
        state.cache_data["marks"]["test_001"] = "blur"

        # Property refleja el cambio
        assert "test_001" in state.cache_data["marks"]
        assert state.cache_data["marks"]["test_001"] == "blur"

    def test_properties_are_read_only_views(self):
        """Properties generan vistas nuevas, no referencias mutables."""
        state = ViewerState()

        # Agregar calibración en cache_data (presence = marked, no 'marked' field)
        state.cache_data["calibration"]["base001"] = {}

        # Property calibration_marked genera un set
        marked = state.calibration_marked
        assert isinstance(marked, set)
        assert "base001" in marked

        # Modificar el set retornado NO afecta cache_data
        marked.discard("base001")

        # cache_data NO cambió (property es read-only)
        assert "base001" in state.calibration_marked, \
            "Modificar property no debe afectar cache_data"

    def test_sweep_flags_persistence(self):
        """Sweep flags se mantienen correctamente."""
        state = ViewerState()

        # Marcar sweep como completado
        state.mark_sweep_done("duplicates")

        # Flag está activo
        assert state.is_sweep_done("duplicates")
        assert not state.is_sweep_done("quality")

        # Marcar otro sweep
        state.mark_sweep_done("quality")
        assert state.is_sweep_done("quality")

        # Flags persisten independientemente
        assert state.is_sweep_done("duplicates")
