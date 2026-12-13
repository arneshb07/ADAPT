import cv2
import numpy as np

from src.surface_inspection import compare_surface


def test_identical_images_have_no_difference():
    reference = np.full((100, 120, 3), 180, dtype=np.uint8)

    result = compare_surface(reference, reference.copy())

    assert result.valid
    assert result.difference_ratio == 0.0
    assert result.candidate_count == 0


def test_changed_region_is_highlighted():
    reference = np.full((100, 120, 3), 180, dtype=np.uint8)
    sample = reference.copy()

    # Synthetic dark patch used only to test the algorithm.
    cv2.rectangle(sample, (40, 30), (70, 60), (0, 0, 0), -1)

    result = compare_surface(
        reference,
        sample,
        pixel_threshold=25,
        min_component_area=30,
    )

    assert result.valid
    assert result.difference_ratio > 0
    assert result.candidate_count >= 1
    assert result.difference_mask is not None
    assert result.annotated_image is not None


def test_different_dimensions_require_review():
    reference = np.zeros((100, 100, 3), dtype=np.uint8)
    sample = np.zeros((120, 100, 3), dtype=np.uint8)

    result = compare_surface(reference, sample)

    assert not result.valid
    assert "dimensions differ" in result.reason.lower()


def test_missing_reference_is_rejected():
    sample = np.zeros((100, 100, 3), dtype=np.uint8)

    result = compare_surface(None, sample)

    assert not result.valid
