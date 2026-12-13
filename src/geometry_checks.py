from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class GeometryResult:
    valid_image: bool
    edge_density: float
    contour_count: int
    annotated_image: np.ndarray | None
    reason: str


def inspect_geometry(image: np.ndarray) -> GeometryResult:
    """
    Extract basic geometric evidence from an image.

    This is a baseline feature extractor, not a trained
    assembly-defect detector.
    """
    if image is None or image.size == 0:
        return GeometryResult(
            False, 0.0, 0, None, "No valid image supplied"
        )

    if image.ndim != 3 or image.shape[2] != 3:
        return GeometryResult(
            False, 0.0, 0, None, "Expected a three-channel BGR image"
        )

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    edge_density = float(np.count_nonzero(edges) / edges.size)

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    annotated = image.copy()
    cv2.drawContours(annotated, contours, -1, (0, 255, 0), 2)

    return GeometryResult(
        valid_image=True,
        edge_density=edge_density,
        contour_count=len(contours),
        annotated_image=annotated,
        reason="Geometric features extracted; defect status not established",
    )
