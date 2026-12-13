from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class ImageResult:
    valid: bool
    image: np.ndarray | None
    reason: str
    width: int = 0
    height: int = 0
    blur_score: float | None = None


def load_image(path: str | Path) -> ImageResult:
    """Load an image and perform basic input-quality checks."""
    path = Path(path)

    if not path.is_file():
        return ImageResult(False, None, "Image file not found")

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)

    if image is None:
        return ImageResult(False, None, "File could not be decoded as an image")

    height, width = image.shape[:2]

    if width < 64 or height < 64:
        return ImageResult(
            False, image, "Image resolution is too small", width, height
        )

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    return ImageResult(
        valid=True,
        image=image,
        reason="Image loaded successfully",
        width=width,
        height=height,
        blur_score=blur_score,
    )
