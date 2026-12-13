"""Shared inspection adapter for the virtual cell. No hardware I/O."""
from dataclasses import dataclass
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from src.decision_engine import InspectionEvidence, decide
from src.geometry_checks import inspect_geometry
from src.surface_inspection import compare_surface


@dataclass
class PipelineResult:
    decision: str
    reason: str
    elapsed_ms: float
    anomaly_score: float | None = None
    anomaly_map: np.ndarray | None = None
    surface: object | None = None
    geometry: object | None = None
    analysis_image: np.ndarray | None = None


def inspect_part(reference, sample, detector, *, pixel_threshold=25,
                 min_component_area=100, anomaly_threshold=0.30):
    """Run existing algorithms; incomplete checks conservatively require REVIEW."""
    start = perf_counter()
    result = PipelineResult('REVIEW', '', 0.0)

    def finish(reason=None):
        if reason is not None:
            result.reason = reason
        result.elapsed_ms = (perf_counter() - start) * 1000
        return result

    def valid(image):
        return (isinstance(image, np.ndarray) and image.ndim == 3
                and image.shape[2] == 3 and min(image.shape[:2]) >= 64
                and image.dtype == np.uint8)

    if not valid(reference) or not valid(sample):
        return finish('Missing or invalid image (minimum 64 × 64 BGR uint8).')
    if reference.shape != sample.shape:
        return finish('Reference and sample dimensions differ.')
    if not np.isfinite(anomaly_threshold) or anomaly_threshold < 0:
        return finish('Invalid anomaly threshold.')

    exact_match = np.array_equal(reference, sample)
    try:
        if exact_match:
            # Pixel identity is only a surface-comparison sanity check.
            result.surface = SimpleNamespace(valid=True, aligned_sample=sample.copy(),
                alignment_used=False, candidate_count=0, difference_ratio=0.0,
                annotated_image=sample.copy(),
                difference_mask=np.zeros(sample.shape[:2], dtype=np.uint8),
                reason='Pixel-identical images; surface difference is zero.')
        else:
            result.surface = compare_surface(reference, sample,
                pixel_threshold=pixel_threshold, min_component_area=min_component_area)
        if not result.surface.valid:
            return finish('Surface comparison incomplete: ' + result.surface.reason)
        aligned = result.surface.aligned_sample
        if not valid(aligned) or aligned.shape != sample.shape:
            return finish('No valid analysis image returned by surface comparison.')
        result.analysis_image = aligned
        result.geometry = inspect_geometry(aligned)
        if not result.geometry.valid_image:
            return finish('Geometry analysis incomplete.')
        prediction = detector.predict_image(aligned)
        score = float(prediction['anomaly_score'])
        amap = prediction['anomaly_map']
        if (not np.isfinite(score) or score < 0 or not isinstance(amap, np.ndarray)
                or amap.dtype != np.uint8 or amap.shape != aligned.shape[:2]):
            return finish('Invalid anomaly score or display map.')
        result.anomaly_score, result.anomaly_map = score, amap
        # Alignment failure is treated as incomplete evidence, not as PASS.
        if not exact_match and not result.surface.alignment_used:
            return finish('Alignment not confirmed; operator review required.')
        verdict = decide(InspectionEvidence(
            image_valid=True, quality_acceptable=True, hard_failure=False,
            anomaly_score=score, anomaly_threshold=float(anomaly_threshold),
            surface_difference_detected=result.surface.candidate_count > 0))
        result.decision, result.reason = verdict.decision.value, verdict.reason
        return finish()
    except Exception as exc:
        return finish(f'Inspection incomplete: {type(exc).__name__}: {exc}')
