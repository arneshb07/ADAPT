import numpy as np

from src.geometry_checks import inspect_geometry


def test_blank_image_returns_geometric_features():
    image = np.zeros((120, 160, 3), dtype=np.uint8)

    result = inspect_geometry(image)

    assert result.valid_image
    assert result.annotated_image is not None
    assert result.contour_count >= 0
    assert 0.0 <= result.edge_density <= 1.0


def test_invalid_image_is_rejected():
    result = inspect_geometry(None)

    assert not result.valid_image
    assert result.annotated_image is None


def test_wrong_image_shape_is_rejected():
    image = np.zeros((100, 100), dtype=np.uint8)

    result = inspect_geometry(image)

    assert not result.valid_image
