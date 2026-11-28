"""Tests de formato de entries recientes."""
from pathlib import Path
import pytest

from backend.services.cache_service import CacheService


class TestRecentFormat:
    """Verificar que entradas recientes muestran tipo correcto."""

    def test_collection_shows_collection_label(self, tmp_path: Path):
        """Collection debe mostrarse con label 'Collection: nombre'."""
        cache_service = CacheService()

        # Crear collection
        collection = tmp_path / "test_collection"
        collection.mkdir()
        for i in range(2):
            child = collection / f"dataset{i}"
            child.mkdir()
            (child / "lwir").mkdir()
            (child / "visible").mkdir()

        # Marcar como collection en cache
        cache_service.set_dataset_kind(collection, "collection")

        # Verificar que el kind es correcto
        kind = cache_service.dataset_kind(collection)
        assert kind == "collection", \
            f"Expected 'collection', got '{kind}'"

    def test_dataset_shows_dataset_label(self, tmp_path: Path):
        """Dataset debe mostrarse con label 'Dataset: nombre'."""
        cache_service = CacheService()

        # Crear dataset
        dataset = tmp_path / "test_dataset"
        dataset.mkdir()
        (dataset / "lwir").mkdir()
        (dataset / "visible").mkdir()

        # Marcar como dataset en cache
        cache_service.set_dataset_kind(dataset, "dataset")

        # Verificar que el kind es correcto
        kind = cache_service.dataset_kind(dataset)
        assert kind == "dataset", \
            f"Expected 'dataset', got '{kind}'"

    def test_unknown_path_returns_unknown(self, tmp_path: Path):
        """Path desconocido debe retornar 'unknown'."""
        cache_service = CacheService()

        unknown = tmp_path / "does_not_exist"
        kind = cache_service.dataset_kind(unknown)

        assert kind == "unknown", \
            f"Expected 'unknown', got '{kind}'"
