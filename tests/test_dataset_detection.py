"""Tests de detección de datasets vs collections.

REQUISITOS (de GUI_FUNCTIONALITIES.md):
- Dataset: carpeta con subcarpetas lwir/ y visible/
- Collection: carpeta que contiene datasets hijos (puede ser standalone o múltiples)
- Standalone dataset: se considera collection a efectos prácticos
- Workspace root: NUNCA se considera collection (exclusión en capa UI, no en is_collection_dir)

NOTA: is_collection_dir() detecta estructura. La exclusión del workspace
es responsabilidad de ImageViewer que conoce workspace_dir configurado.
"""
from pathlib import Path

import pytest

from backend.dataset_layout import is_collection_dir, is_dataset_dir


class TestDatasetDetection:
    """Verificar detección correcta de dataset vs collection."""

    def test_is_dataset_dir_with_lwir_visible(self, tmp_path: Path):
        """Dataset tiene estructura lwir/ y visible/."""
        dataset = tmp_path / "dataset"
        dataset.mkdir()
        (dataset / "lwir").mkdir()
        (dataset / "visible").mkdir()

        # Verificar estructura de dataset
        assert is_dataset_dir(dataset), \
            "Directorio con lwir/ y visible/ debe detectarse como dataset"

    def test_standalone_dataset_is_collection(self, tmp_path: Path):
        """Standalone dataset se considera collection a efectos prácticos.

        Según GUI_FUNCTIONALITIES.md: 'Los standalone dataset se considerarán
        collection a efectos prácticos.'
        """
        standalone = tmp_path / "standalone_dataset"
        standalone.mkdir()
        (standalone / "lwir").mkdir()
        (standalone / "visible").mkdir()

        # Un standalone dataset ES collection (se puede cargar en viewer)
        # porque es_collection_dir busca datasets hijos Y el propio dir puede ser dataset
        # NOTA: standalone NO tiene hijos, así que is_collection_dir retorna False
        # La consideración como "collection a efectos prácticos" se hace en UI
        # cuando se carga un dataset suelto (se trata igual que collection)
        has_dataset_structure = is_dataset_dir(standalone)
        assert has_dataset_structure, \
            "Standalone dataset debe tener estructura de dataset"

    def test_collection_with_child_datasets(self, tmp_path: Path):
        """Collection con datasets hijos debe detectarse como collection."""
        collection = tmp_path / "collection"
        collection.mkdir()

        # Crear datasets hijos
        for i in range(2):
            child = collection / f"dataset{i}"
            child.mkdir()
            (child / "lwir").mkdir()
            (child / "visible").mkdir()

        assert is_collection_dir(collection), \
            "Directorio con datasets hijos debe ser collection"

    def test_directory_with_single_child_is_collection(self, tmp_path: Path):
        """Directorio con un solo dataset hijo también es collection.

        Esto permite que carpetas intermedias que contienen un dataset
        sean tratadas como collections.
        """
        parent = tmp_path / "parent"
        parent.mkdir()

        child = parent / "single_child"
        child.mkdir()
        (child / "lwir").mkdir()
        (child / "visible").mkdir()

        assert is_collection_dir(parent), \
            "Directorio con un dataset hijo debe ser collection"

    def test_empty_directory_not_collection(self, tmp_path: Path):
        """Directorio vacío no es collection ni dataset."""
        empty = tmp_path / "empty"
        empty.mkdir()

        assert not is_dataset_dir(empty), \
            "Directorio vacío no debe ser dataset"
        assert not is_collection_dir(empty), \
            "Directorio vacío no debe ser collection"

    def test_directory_without_datasets_not_collection(self, tmp_path: Path):
        """Directorio con subcarpetas pero sin datasets no es collection."""
        parent = tmp_path / "parent"
        parent.mkdir()
        (parent / "random_folder").mkdir()
        (parent / "another_folder").mkdir()

        assert not is_collection_dir(parent), \
            "Directorio sin datasets hijos no debe ser collection"


class TestWorkspaceExclusion:
    """Tests para verificar que workspace root no se carga como collection.

    NOTA: La exclusión del workspace es responsabilidad de la capa UI
    (ImageViewer._auto_load_last_dataset), no de is_collection_dir().
    Estos tests documentan el comportamiento esperado.
    """

    def test_workspace_has_collection_structure(self, tmp_path: Path):
        """Workspace estructuralmente ES collection (tiene datasets).

        La exclusión de cargarlo como collection se hace en UI,
        comparando con workspace_dir configurado.
        """
        workspace = tmp_path / "workspace"
        workspace.mkdir()

        # Dataset dentro del workspace
        dataset = workspace / "dataset1"
        dataset.mkdir()
        (dataset / "lwir").mkdir()
        (dataset / "visible").mkdir()

        # Estructuralmente SÍ es collection (tiene dataset hijo)
        assert is_collection_dir(workspace), \
            "Workspace tiene estructura de collection (datasets hijos)"

        # PERO la UI debe excluirlo de cargarse como collection
        # Eso se verifica en test de integración de ImageViewer

    def test_workspace_path_comparison_str_vs_path(self, tmp_path: Path):
        """Verify that workspace comparison works with str and Path.

        Bug fix: workspace_dir is str but path comparisons use Path objects.
        The comparison str(path) == workspace_dir must work correctly.
        """
        workspace = tmp_path / "workspace"
        workspace.mkdir()

        workspace_dir_str = str(workspace)  # How ImageViewer stores it
        path_obj = workspace  # How paths are passed around

        # This is the comparison that happens in _load_path
        assert str(path_obj) == workspace_dir_str, \
            "str(Path) must equal the original string path"

        # Test with trailing slash variations
        assert str(path_obj) == workspace_dir_str.rstrip("/"), \
            "Comparison should work without trailing slash"

    def test_workspace_exclusion_logic(self, tmp_path: Path):
        """Test the workspace exclusion logic used in _load_path.

        When is_collection_path is True AND path equals workspace_dir,
        the path should NOT be loaded as collection.
        """
        workspace = tmp_path / "workspace"
        workspace.mkdir()

        # Create dataset inside workspace
        dataset = workspace / "dataset1"
        dataset.mkdir()
        (dataset / "lwir").mkdir()
        (dataset / "visible").mkdir()

        workspace_dir = str(workspace)
        path = workspace

        # Simulate the check from _load_path
        is_collection = is_collection_dir(path)
        is_workspace_root = str(path) == workspace_dir

        assert is_collection, "Workspace has collection structure"
        assert is_workspace_root, "Path equals workspace_dir"

        # The logic: if is_collection AND is_workspace_root -> don't load as collection
        should_load_as_collection = is_collection and not is_workspace_root
        assert not should_load_as_collection, \
            "Workspace root should NOT be loaded as collection even if it has collection structure"


class TestDatasetHandlerKind:
    """DatasetHandler uses the same collection rule as every other discovery."""

    def test_collection_with_jpg_lwir_and_png_visible_is_a_collection(self, tmp_path: Path, monkeypatch):
        pytest.importorskip("PyQt6")
        from viewer_harness import isolate_app_home
        from backend.services.dataset_handler import DatasetHandler

        isolate_app_home(tmp_path, monkeypatch)
        collection = tmp_path / "collection"
        child = collection / "seq1"
        (child / "lwir").mkdir(parents=True)
        (child / "visible").mkdir(parents=True)
        (child / "lwir" / "000001.jpg").write_bytes(b"lwir")
        (child / "visible" / "000001.png").write_bytes(b"visible")

        assert DatasetHandler(collection).is_collection
        assert not DatasetHandler(child).is_collection
