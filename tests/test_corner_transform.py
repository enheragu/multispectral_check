"""Tests for corner point transformations in stereo alignment."""
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pytest
import numpy as np


class TestAlignmentTransform:
    """Test AlignmentTransform corner transformation methods."""

    def test_lwir_transform_no_rectified(self):
        """Test LWIR corner transform without rectification."""
        from backend.utils.stereo_alignment import AlignmentTransform

        # Create a simple transform: scale 2x, offset (10, 20), no crop
        transform = AlignmentTransform(
            vis_matrix=np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32),
            lwir_offset=(10, 20),
            lwir_scale=2.0,
            output_size=(640, 480),
            fov_corners_out=np.array([[0, 0], [640, 0], [640, 480], [0, 480]]),
            lwir_crop_offset=(0, 0),
        )

        # Normalized corners at (0.5, 0.5) on a 100x100 image
        corners = np.array([[0.5, 0.5]], dtype=np.float32)
        original_size = (100, 100)

        result = transform.transform_lwir_corners_complete(
            corners,
            original_size,
            view_rectified=False,
            camera_matrix=None,
            distortion=None,
        )

        # Expected: (50 * 2 + 10, 50 * 2 + 20) = (110, 120)
        assert result.shape == (1, 2)
        assert abs(result[0, 0] - 110) < 0.1, f"Expected x=110, got {result[0, 0]}"
        assert abs(result[0, 1] - 120) < 0.1, f"Expected y=120, got {result[0, 1]}"

    def test_lwir_transform_with_crop_offset(self):
        """Test LWIR corner transform with crop offset."""
        from backend.utils.stereo_alignment import AlignmentTransform

        # Create transform with crop offset (5, 10)
        transform = AlignmentTransform(
            vis_matrix=np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32),
            lwir_offset=(0, 0),
            lwir_scale=1.0,
            output_size=(640, 480),
            fov_corners_out=np.array([[0, 0], [640, 0], [640, 480], [0, 480]]),
            lwir_crop_offset=(5, 10),
        )

        # Corner at pixel (50, 50) on 100x100 image
        corners = np.array([[0.5, 0.5]], dtype=np.float32)
        original_size = (100, 100)

        result = transform.transform_lwir_corners_complete(
            corners,
            original_size,
            view_rectified=False,
            camera_matrix=None,
            distortion=None,
        )

        # Expected: (50 - 5, 50 - 10) = (45, 40)
        assert abs(result[0, 0] - 45) < 0.1, f"Expected x=45, got {result[0, 0]}"
        assert abs(result[0, 1] - 40) < 0.1, f"Expected y=40, got {result[0, 1]}"

    def test_lwir_transform_full_chain(self):
        """Test LWIR corner transform with scale, offset, and crop."""
        from backend.utils.stereo_alignment import AlignmentTransform

        # Simulate realistic values from max_overlap
        transform = AlignmentTransform(
            vis_matrix=np.array([[1, 0, 50], [0, 1, 5]], dtype=np.float32),
            lwir_offset=(33, 148),
            lwir_scale=2.5,
            output_size=(1656, 1359),
            fov_corners_out=np.array([[0, 0], [1656, 0], [1656, 1359], [0, 1359]]),
            lwir_crop_offset=(2, 3),
        )

        # Corner at normalized (0.2285, 0.0380) on 640x480 LWIR
        corners = np.array([[0.2285, 0.0380]], dtype=np.float32)
        original_size = (640, 480)

        result = transform.transform_lwir_corners_complete(
            corners,
            original_size,
            view_rectified=False,  # No undistort for this test
            camera_matrix=None,
            distortion=None,
        )

        # Manual calculation:
        # pixel = (0.2285 * 640, 0.0380 * 480) = (146.24, 18.24)
        # after crop: (146.24 - 2, 18.24 - 3) = (144.24, 15.24)
        # after scale+offset: (144.24 * 2.5 + 33, 15.24 * 2.5 + 148) = (393.6, 186.1)
        expected_x = (0.2285 * 640 - 2) * 2.5 + 33
        expected_y = (0.0380 * 480 - 3) * 2.5 + 148

        assert abs(result[0, 0] - expected_x) < 1.0, f"Expected x={expected_x:.1f}, got {result[0, 0]:.1f}"
        assert abs(result[0, 1] - expected_y) < 1.0, f"Expected y={expected_y:.1f}, got {result[0, 1]:.1f}"

    def test_vis_transform_affine(self):
        """Test Visible corner transform with affine matrix."""
        from backend.utils.stereo_alignment import AlignmentTransform

        # Affine transform: translate by (50, 5)
        transform = AlignmentTransform(
            vis_matrix=np.array([[1, 0, 50], [0, 1, 5]], dtype=np.float32),
            lwir_offset=(0, 0),
            lwir_scale=1.0,
            output_size=(1600, 1200),
            fov_corners_out=np.array([[0, 0], [1600, 0], [1600, 1200], [0, 1200]]),
            lwir_crop_offset=(0, 0),
        )

        # Corner at normalized (0.25, 0.15) on 1600x1200 visible
        corners = np.array([[0.25, 0.15]], dtype=np.float32)
        original_size = (1600, 1200)

        result = transform.transform_vis_corners_complete(
            corners,
            original_size,
            view_rectified=False,
            camera_matrix=None,
            distortion=None,
        )

        # Expected: (400 + 50, 180 + 5) = (450, 185)
        expected_x = 0.25 * 1600 + 50
        expected_y = 0.15 * 1200 + 5

        assert abs(result[0, 0] - expected_x) < 0.1, f"Expected x={expected_x}, got {result[0, 0]}"
        assert abs(result[0, 1] - expected_y) < 0.1, f"Expected y={expected_y}, got {result[0, 1]}"

    def test_multiple_corners(self):
        """Test transformation of multiple corners at once."""
        from backend.utils.stereo_alignment import AlignmentTransform

        transform = AlignmentTransform(
            vis_matrix=np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32),
            lwir_offset=(0, 0),
            lwir_scale=2.0,
            output_size=(640, 480),
            fov_corners_out=np.array([[0, 0], [640, 0], [640, 480], [0, 480]]),
            lwir_crop_offset=(0, 0),
        )

        # Grid of 4 corners
        corners = np.array([
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
        ], dtype=np.float32)
        original_size = (100, 100)

        result = transform.transform_lwir_corners_complete(
            corners,
            original_size,
            view_rectified=False,
            camera_matrix=None,
            distortion=None,
        )

        assert result.shape == (4, 2)
        # (0,0) -> (0,0)
        assert abs(result[0, 0]) < 0.1
        assert abs(result[0, 1]) < 0.1
        # (100,0) -> (200,0)
        assert abs(result[1, 0] - 200) < 0.1
        # (0,100) -> (0,200)
        assert abs(result[2, 1] - 200) < 0.1
        # (100,100) -> (200,200)
        assert abs(result[3, 0] - 200) < 0.1
        assert abs(result[3, 1] - 200) < 0.1


class TestTransformConsistency:
    """Test that LWIR and Visible transforms are consistent."""

    def test_same_physical_point_aligns(self):
        """Test that the same physical point on both cameras aligns in output."""
        from backend.utils.stereo_alignment import AlignmentTransform

        # In a well-calibrated stereo pair, the same physical point
        # should map to the same output coordinates
        transform = AlignmentTransform(
            # Visible is translated to match LWIR
            vis_matrix=np.array([[1, 0, 50], [0, 1, 100]], dtype=np.float32),
            # LWIR is scaled and offset
            lwir_offset=(50, 100),
            lwir_scale=2.5,
            output_size=(1600, 1200),
            fov_corners_out=np.array([[0, 0], [1600, 0], [1600, 1200], [0, 1200]]),
            lwir_crop_offset=(0, 0),
        )

        # LWIR corner at center
        lwir_corner = np.array([[0.5, 0.5]], dtype=np.float32)
        lwir_size = (640, 480)

        # Visible corner at equivalent position (scaled by ratio)
        # If LWIR (320, 240) maps to output (320*2.5+50, 240*2.5+100) = (850, 700)
        # Then visible should be at (850-50, 700-100) = (800, 600)
        # Normalized: (800/1600, 600/1200) = (0.5, 0.5)
        vis_corner = np.array([[0.5, 0.5]], dtype=np.float32)
        vis_size = (1600, 1200)

        lwir_result = transform.transform_lwir_corners_complete(
            lwir_corner, lwir_size, False, None, None
        )
        vis_result = transform.transform_vis_corners_complete(
            vis_corner, vis_size, False, None, None
        )

        # Both should map to (850, 700)
        assert abs(lwir_result[0, 0] - vis_result[0, 0]) < 1.0
        assert abs(lwir_result[0, 1] - vis_result[0, 1]) < 1.0
