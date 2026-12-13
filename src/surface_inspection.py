from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class SurfaceInspectionResult:
    valid: bool
    reason: str
    annotated_image: np.ndarray | None
    difference_mask: np.ndarray | None
    candidate_count: int
    difference_ratio: float
    aligned_sample: np.ndarray | None = None
    alignment_used: bool = False
    alignment_inliers: int = 0


def _invalid_result(reason: str) -> SurfaceInspectionResult:
    return SurfaceInspectionResult(
        valid=False,
        reason=reason,
        annotated_image=None,
        difference_mask=None,
        candidate_count=0,
        difference_ratio=0.0,
        aligned_sample=None,
        alignment_used=False,
        alignment_inliers=0,
    )


def _extract_object_mask(image: np.ndarray) -> np.ndarray:
    """Extract the main foreground component against a dark background."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)

    _, mask = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Metal reflections can fragment the foreground, so close small gaps.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel, iterations=2
    )

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return np.zeros(gray.shape, dtype=np.uint8)

    largest = max(contours, key=cv2.contourArea)

    object_mask = np.zeros(gray.shape, dtype=np.uint8)
    cv2.drawContours(
        object_mask, [largest], -1, 255, thickness=cv2.FILLED
    )

    return object_mask


def _align_sample(
    reference: np.ndarray,
    sample: np.ndarray,
    reference_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """
    Align a similarly sized sample using ECC Euclidean registration.

    ECC estimates translation and rotation. It does not correct perspective
    or large scale changes. A failed registration returns the original image.
    """
    height, width = reference.shape[:2]

    ref_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    sample_gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)

    # Smooth high-frequency metal texture to make alignment less sensitive
    # to individual scratches, grain and sensor noise.
    ref_gray = cv2.GaussianBlur(ref_gray, (5, 5), 0)
    sample_gray = cv2.GaussianBlur(sample_gray, (5, 5), 0)

    # ECC expects a floating-point warp matrix.
    warp = np.eye(2, 3, dtype=np.float32)

    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        150,
        1e-6,
    )

    try:
        correlation, warp = cv2.findTransformECC(
            ref_gray,
            sample_gray,
            warp,
            cv2.MOTION_EUCLIDEAN,
            criteria,
            inputMask=reference_mask,
            gaussFiltSize=5,
        )

        # Reject extremely poor registrations instead of silently trusting
        # a transform that could create misleading candidate regions.
        if not np.isfinite(correlation) or correlation < 0.35:
            raise cv2.error(
                "ECC registration confidence was too low"
            )

        aligned = cv2.warpAffine(
            sample,
            warp,
            (width, height),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

        sample_mask = _extract_object_mask(sample)

        aligned_mask = cv2.warpAffine(
            sample_mask,
            warp,
            (width, height),
            flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        # ECC can converge on a misleading transform for highly symmetric
        # objects. Check that most of the smaller foreground still overlaps.
        overlap = cv2.bitwise_and(reference_mask, aligned_mask)
        ref_area = cv2.countNonZero(reference_mask)
        sample_area = cv2.countNonZero(aligned_mask)
        overlap_area = cv2.countNonZero(overlap)

        smaller_area = min(ref_area, sample_area)
        if smaller_area == 0 or overlap_area / smaller_area < 0.65:
            raise cv2.error("ECC alignment foreground overlap was too low")

        return aligned, aligned_mask, True

    except (cv2.error, ValueError, FloatingPointError):
        # Do not claim successful alignment if registration fails.
        original_mask = _extract_object_mask(sample)
        return sample.copy(), original_mask, False


def compare_surface(
    reference: np.ndarray,
    sample: np.ndarray,
    pixel_threshold: int = 25,
    min_component_area: int = 80,
) -> SurfaceInspectionResult:
    """
    Compare a sample against a known-good reference.

    Returns candidate image-difference regions, not confirmed defects.
    Images must be same-sized, three-channel BGR NumPy arrays.
    """

    # 1. Validate inputs.
    if (
        not isinstance(reference, np.ndarray)
        or not isinstance(sample, np.ndarray)
        or reference.size == 0
        or sample.size == 0
    ):
        return _invalid_result("One or both images are empty or invalid.")

    if (
        reference.ndim != 3
        or sample.ndim != 3
        or reference.shape[2] != 3
        or sample.shape[2] != 3
    ):
        return _invalid_result(
            "Expected two three-channel BGR colour images."
        )

    if reference.shape[:2] != sample.shape[:2]:
        return _invalid_result(
            "Image dimensions differ; comparison requires matching image sizes."
        )

    if reference.shape[0] < 2 or reference.shape[1] < 2:
        return _invalid_result("Images are too small.")

    if (
        not isinstance(pixel_threshold, (int, np.integer))
        or not 0 <= pixel_threshold <= 255
    ):
        return _invalid_result(
            "Pixel threshold must be an integer from 0 to 255."
        )

    if (
        not isinstance(min_component_area, (int, np.integer))
        or min_component_area < 1
    ):
        return _invalid_result(
            "Minimum component area must be a positive integer."
        )

    # 2. Segment the reference component.
    reference_mask = _extract_object_mask(reference)

    if cv2.countNonZero(reference_mask) == 0:
        return _invalid_result(
            "Could not segment the reference component from its background."
        )

    # 3. Align sample rotation and translation.
    aligned_sample, aligned_mask, alignment_used = _align_sample(
        reference, sample, reference_mask
    )

    # 4. Compare only pixels belonging to BOTH component masks.
    comparison_mask = cv2.bitwise_and(
        reference_mask, aligned_mask
    )

    valid_pixels = cv2.countNonZero(comparison_mask)

    if valid_pixels == 0:
        return _invalid_result(
            "No overlapping component area was found."
        )

    # 5. Reduce sensitivity to fine surface texture and noise.
    ref_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    sample_gray = cv2.cvtColor(aligned_sample, cv2.COLOR_BGR2GRAY)

    ref_blurred = cv2.GaussianBlur(ref_gray, (9, 9), 0)
    sample_blurred = cv2.GaussianBlur(sample_gray, (9, 9), 0)

    # Normalize brightness and contrast within the component.
    # This reduces false differences caused by moderate illumination changes.
    ref_values = ref_blurred[comparison_mask > 0].astype(np.float32)
    sample_values = sample_blurred[comparison_mask > 0].astype(np.float32)

    ref_mean, ref_std = float(ref_values.mean()), float(ref_values.std())
    sample_mean, sample_std = (
        float(sample_values.mean()),
        float(sample_values.std()),
    )

    ref_normalized = (
        (ref_blurred.astype(np.float32) - ref_mean)
        / max(ref_std, 1.0)
    )
    sample_normalized = (
        (sample_blurred.astype(np.float32) - sample_mean)
        / max(sample_std, 1.0)
    )

    difference = np.abs(ref_normalized - sample_normalized)
    difference = np.clip(difference * 32.0, 0, 255).astype(np.uint8)

    _, difference_mask = cv2.threshold(
        difference,
        int(pixel_threshold),
        255,
        cv2.THRESH_BINARY,
    )

    difference_mask = cv2.bitwise_and(
        difference_mask, comparison_mask
    )

    # Remove isolated noise and smooth small gaps.
    open_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (3, 3)
    )
    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (5, 5)
    )

    difference_mask = cv2.morphologyEx(
        difference_mask,
        cv2.MORPH_OPEN,
        open_kernel,
        iterations=1,
    )
    difference_mask = cv2.morphologyEx(
        difference_mask,
        cv2.MORPH_CLOSE,
        close_kernel,
        iterations=1,
    )
    difference_mask = cv2.bitwise_and(
        difference_mask, comparison_mask
    )

    # 6. Draw only reasonably sized connected candidate regions.
    contours, _ = cv2.findContours(
        difference_mask.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    annotated_image = aligned_sample.copy()
    candidate_count = 0

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < int(min_component_area):
            continue

        x, y, box_width, box_height = cv2.boundingRect(contour)

        cv2.rectangle(
            annotated_image,
            (x, y),
            (x + box_width, y + box_height),
            (0, 0, 255),
            2,
        )
        candidate_count += 1

    # Ratio is calculated only inside the overlapping foreground.
    differing_pixels = cv2.countNonZero(difference_mask)
    difference_ratio = float(differing_pixels / valid_pixels)

    if alignment_used:
        reason = (
            "ECC rotation and translation alignment completed. "
            "Highlighted regions are candidate differences, not confirmed "
            "defects. Lighting and harmless texture changes may remain."
        )
    else:
        reason = (
            "Reliable ECC alignment could not be confirmed. "
            "Comparison is provisional; position or rotation differences "
            "may create false candidate regions."
        )

    return SurfaceInspectionResult(
        valid=True,
        reason=reason,
        annotated_image=annotated_image,
        difference_mask=difference_mask,
        candidate_count=candidate_count,
        difference_ratio=difference_ratio,
        aligned_sample=aligned_sample,
        alignment_used=alignment_used,
        alignment_inliers=0,
    )
