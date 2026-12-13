import cv2
import numpy as np

from src.image_input import load_image


def test_missing_image_returns_invalid_result(tmp_path):
    result = load_image(tmp_path / "missing.png")

    assert result.valid is False
    assert result.image is None
    assert result.reason == "Image file not found"


def test_valid_image_loads_successfully(tmp_path):
    image_path = tmp_path / "sample.png"
    image = np.full((120, 160, 3), 128, dtype=np.uint8)

    assert cv2.imwrite(str(image_path), image)

    result = load_image(image_path)

    assert result.valid is True
    assert result.image is not None
    assert result.width == 160
    assert result.height == 120
    assert result.blur_score is not None


def test_tiny_image_is_rejected(tmp_path):
    image_path = tmp_path / "tiny.png"
    image = np.zeros((32, 32, 3), dtype=np.uint8)

    assert cv2.imwrite(str(image_path), image)

    result = load_image(image_path)

    assert result.valid is False
    assert result.reason == "Image resolution is too small"
