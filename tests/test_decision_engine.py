from src.decision_engine import (
    Decision,
    InspectionEvidence,
    decide,
)


def test_invalid_image_requires_review():
    result = decide(
        InspectionEvidence(
            image_valid=False,
            quality_acceptable=False,
        )
    )
    assert result.decision == Decision.REVIEW


def test_hard_failure_is_rejected():
    result = decide(
        InspectionEvidence(
            image_valid=True,
            quality_acceptable=True,
            hard_failure=True,
        )
    )
    assert result.decision == Decision.FAIL


def test_high_anomaly_score_requires_review():
    result = decide(
        InspectionEvidence(
            image_valid=True,
            quality_acceptable=True,
            anomaly_score=0.8,
            anomaly_threshold=0.5,
        )
    )
    assert result.decision == Decision.REVIEW


def test_good_evidence_passes():
    result = decide(
        InspectionEvidence(
            image_valid=True,
            quality_acceptable=True,
        )
    )
    assert result.decision == Decision.PASS
