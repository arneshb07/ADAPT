from dataclasses import dataclass
from enum import Enum


class Decision(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    REVIEW = "REVIEW"


@dataclass
class InspectionEvidence:
    image_valid: bool
    quality_acceptable: bool
    hard_failure: bool = False
    anomaly_score: float | None = None
    anomaly_threshold: float | None = None
    surface_difference_detected: bool = False


@dataclass
class InspectionResult:
    decision: Decision
    reason: str


def decide(evidence: InspectionEvidence) -> InspectionResult:
    """Combine available evidence into a preliminary inspection decision."""

    if not evidence.image_valid:
        return InspectionResult(Decision.REVIEW, "Image unavailable or invalid")

    if not evidence.quality_acceptable:
        return InspectionResult(
            Decision.REVIEW,
            "One or more required inspection modules did not complete successfully",
        )

    if evidence.hard_failure:
        return InspectionResult(
            Decision.FAIL,
            "A verified hard inspection constraint failed",
        )

    if evidence.surface_difference_detected:
        return InspectionResult(
            Decision.REVIEW,
            "OpenCV detected candidate image differences; operator review required",
        )

    if (evidence.anomaly_score is None) != (evidence.anomaly_threshold is None):
        return InspectionResult(
            Decision.REVIEW,
            "Anomaly score or threshold is unavailable",
        )

    if evidence.anomaly_score is not None and evidence.anomaly_threshold is not None:
        if evidence.anomaly_score < 0 or evidence.anomaly_threshold < 0:
            return InspectionResult(Decision.REVIEW, "Invalid anomaly score or threshold")
        if evidence.anomaly_score >= evidence.anomaly_threshold:
            return InspectionResult(
                Decision.REVIEW,
                "Unusual appearance detected; review required",
            )

    return InspectionResult(
        Decision.PASS,
        "Available checks passed; no candidate differences were reported",
    )
