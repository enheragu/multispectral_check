"""Tests for navigation functionality in datasets and collections.

These tests verify that:
- Navigation (prev/next) works correctly for datasets
- Navigation (prev/next) works correctly for collections
- Collection navigation iterates through all child datasets' images
- Filter navigation respects filter modes
"""
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch


@pytest.mark.stable
class TestNavigationController:
    """Test NavigationController behavior for datasets and collections."""

    def test_navigation_uses_session_total_pairs(self, sample_collection):
        """Navigation should use session.total_pairs() not session.loader.image_bases.

        This is critical for collections where session.loader is None but
        session.collection holds the data.
        """
        from backend.services.navigation_controller import NavigationController
        from backend.services.dataset_session import DatasetSession

        # Create a mock session that simulates a collection (loader is None)
        session = MagicMock(spec=DatasetSession)
        session.has_images.return_value = True
        session.total_pairs.return_value = 100
        session.get_base.return_value = "child/000001"
        session.loader = None  # Collection mode - loader is None
        session.collection = MagicMock()
        session.collection.image_bases = [f"child/{i:06d}" for i in range(100)]

        # Create navigation controller
        nav = NavigationController(
            session=session,
            get_filter_mode=lambda: "all",
            filter_accepts=lambda base: True,
        )

        # Navigation should work even with loader=None
        result = nav.next()
        assert result is True, "Navigation should succeed when session.has_images() is True"
        assert nav.current_index == 1

    def test_navigation_prev_wraps_around(self, sample_collection):
        """Navigation prev at index 0 should wrap to last image."""
        from backend.services.navigation_controller import NavigationController
        from backend.services.dataset_session import DatasetSession

        session = MagicMock(spec=DatasetSession)
        session.has_images.return_value = True
        session.total_pairs.return_value = 10
        session.get_base.return_value = "child/000009"

        nav = NavigationController(
            session=session,
            get_filter_mode=lambda: "all",
            filter_accepts=lambda base: True,
        )
        nav._current_index = 0

        result = nav.prev()
        assert result is True
        assert nav.current_index == 9  # Wrapped to last

    def test_navigation_next_wraps_around(self, sample_collection):
        """Navigation next at last index should wrap to first image."""
        from backend.services.navigation_controller import NavigationController
        from backend.services.dataset_session import DatasetSession

        session = MagicMock(spec=DatasetSession)
        session.has_images.return_value = True
        session.total_pairs.return_value = 10
        session.get_base.return_value = "child/000000"

        nav = NavigationController(
            session=session,
            get_filter_mode=lambda: "all",
            filter_accepts=lambda base: True,
        )
        nav._current_index = 9

        result = nav.next()
        assert result is True
        assert nav.current_index == 0  # Wrapped to first

    def test_navigation_emits_signal_only_once_when_filtered(self):
        """Navigation with filter should emit indexChanged only once, not per iteration."""
        from backend.services.navigation_controller import NavigationController
        from backend.services.dataset_session import DatasetSession

        session = MagicMock(spec=DatasetSession)
        session.has_images.return_value = True
        session.total_pairs.return_value = 100

        # Only base at index 50 passes filter
        def get_base(idx):
            return f"base_{idx:06d}"
        session.get_base.side_effect = get_base

        signal_count = 0
        def count_signal(idx):
            nonlocal signal_count
            signal_count += 1

        nav = NavigationController(
            session=session,
            get_filter_mode=lambda: "delete_candidates",  # Not "all"
            filter_accepts=lambda base: base == "base_000050",
        )
        nav.indexChanged.connect(count_signal)
        nav._current_index = 0

        # Navigate next - should find base_000050 and emit once
        result = nav.next()

        # Should have emitted exactly once when finding the target
        assert signal_count == 1, f"Expected 1 signal emission, got {signal_count}"
        assert nav.current_index == 50

    def test_jump_to_works_for_collections(self):
        """jump_to should work for collections (using session.total_pairs())."""
        from backend.services.navigation_controller import NavigationController
        from backend.services.dataset_session import DatasetSession

        session = MagicMock(spec=DatasetSession)
        session.has_images.return_value = True
        session.total_pairs.return_value = 100
        session.loader = None  # Collection mode

        nav = NavigationController(
            session=session,
            get_filter_mode=lambda: "all",
            filter_accepts=lambda base: True,
        )

        # Jump should work
        result = nav.jump_to(50)
        assert result is True
        assert nav.current_index == 50

        # Jump beyond bounds should fail
        result = nav.jump_to(150)
        assert result is False
        assert nav.current_index == 50  # Unchanged


@pytest.mark.stable
class TestCollectionNavigation:
    """Test that collection navigation iterates through all datasets."""

    def test_collection_image_bases_are_namespaced(self, sample_collection):
        """Collection image_bases should be namespaced as 'child_key/base'."""
        from backend.services.collection import Collection

        collection = Collection(sample_collection)
        success = collection.discover_children()

        assert success, "Collection should discover children"
        assert len(collection.image_bases) > 0, "Collection should have images"

        # All bases should be namespaced
        for base in collection.image_bases:
            assert "/" in base, f"Base '{base}' should be namespaced with '/'"

    def test_collection_total_images_equals_sum_of_children(self, sample_collection):
        """Total images in collection should equal sum of all child datasets."""
        from backend.services.collection import Collection
        from backend.dataset_loader import DatasetLoader

        collection = Collection(sample_collection)
        collection.discover_children()

        # Count images in each child manually
        manual_count = 0
        for child_dir in collection.child_dirs.values():
            loader = DatasetLoader(str(child_dir))
            if loader.load_dataset():
                manual_count += len(loader.image_bases)

        assert len(collection.image_bases) == manual_count



# ---------------------------------------------------------------------------
# The image shown after pairs left for the trash or came back (index_after_change)
# ---------------------------------------------------------------------------
from backend.services.navigation_controller import index_after_change  # noqa: E402


@pytest.mark.parametrize("bases, previous, expected", [
    (["b1", "b3", "b5"], "b3", 1),        # still there: the same image, at its new index
    (["b1", "b2", "b3", "b4", "b5"], "b3", 2),  # pairs restored before it
    (["b1", "b3", "b4", "b5"], "b2", 1),  # gone: the next and the previous are as near, the next wins
    (["b1", "b4", "b5"], "b2", 0),        # gone with the next one: the previous is nearer
    (["b1", "b2", "b3"], "b5", 2),        # the last one gone: the previous one left
    (["b4"], "b1", 0),
    ([], "b1", None),
    (["b1", "b2"], "zz", None),           # unknown image: the caller decides
])
def test_index_after_change(bases, previous, expected):
    assert index_after_change(bases, ["b1", "b2", "b3", "b4", "b5"], previous) == expected
