from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.anomaly_model import AnomalyDetector
from src.surface_inspection import compare_surface
from src.geometry_checks import inspect_geometry
from src.decision_engine import InspectionEvidence, decide


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

TRAIN_FOLDER = (
    ROOT
    / "data"
    / "raw"
    / "mvtec-ad-metal-nut"
    / "metal_nut"
    / "train"
    / "good"
)

OUTPUT_FOLDER = ROOT / "data" / "outputs"
LOG_FILE = OUTPUT_FOLDER / "inspection_log.csv"

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

LOG_COLUMNS = [
    "timestamp",
    "reference_image",
    "sample_image",
    "anomaly_score",
    "anomaly_threshold",
    "surface_difference_ratio",
    "candidate_regions",
    "alignment_used",
    "alignment_inliers",
    "edge_density",
    "contour_count",
    "decision",
    "reason",
]


# ============================================================
# 2. STREAMLIT PAGE
# ============================================================

st.set_page_config(
    page_title="ADAPT | Intelligent Inspection",
    page_icon="ðŸ”Ž",
    layout="wide",
)

st.title("ADAPT")
st.subheader("Automated Defect Analysis and Process Tracking")

st.markdown(
    """
    A software-based visual inspection prototype combining:

    - OpenCV reference-image comparison
    - ResNet18 feature-based anomaly detection
    - Basic geometric feature extraction
    - Confidence-aware PASS / REVIEW / FAIL decisions
    - Inspection logging and EWMA process monitoring
    """
)

st.info(
    "Prototype limitation: image differences, anomaly scores, and "
    "geometric features are inspection signalsâ€”not proof of a physical "
    "defect. Production decisions require validation."
)


# ============================================================
# 3. LOAD THE ANOMALY DETECTOR
# ============================================================

@st.cache_resource(show_spinner="Building the normal-image feature bank...")
def load_detector(training_folder):
    detector = AnomalyDetector(device="cpu")
    count = detector.fit(training_folder)

    if count is None:
        count = getattr(detector, "training_count", 0)

    if count <= 0:
        raise RuntimeError(
            "The model did not load any normal training images. "
            "Check the train/good dataset folder."
        )

    return detector, int(count)


# ============================================================
# 4. SIDEBAR SETTINGS
# ============================================================

with st.sidebar:
    st.header("Inspection settings")

    pixel_threshold = st.slider(
        "Surface pixel threshold",
        min_value=5,
        max_value=100,
        value=25,
        help="Higher values ignore smaller brightness differences.",
    )

    min_component_area = st.slider(
        "Minimum candidate area (pixels)",
        min_value=5,
        max_value=1000,
        value=100,
        step=5,
        help="Smaller connected regions below this area are ignored.",
    )

    anomaly_threshold = st.number_input(
        "Anomaly review threshold",
        min_value=0.0,
        max_value=10.0,
        value=0.30,
        step=0.01,
        format="%.3f",
        help=(
            "Demonstration threshold only. Calibrate it with a separate "
            "validation set. Anomaly scores are not probabilities."
        ),
    )

    st.caption(
        "The anomaly threshold is configurable and has not been "
        "established as a production threshold."
    )

    st.caption("Execution mode: CPU")


# ============================================================
# 5. VERIFY DATASET PATH AND INITIALISE MODEL
# ============================================================

if not TRAIN_FOLDER.is_dir():
    st.error(
        "Normal training folder not found:\n\n"
        f"{TRAIN_FOLDER}\n\n"
        "Verify that the MVTec metal_nut dataset is extracted correctly."
    )
    st.stop()

try:
    with st.spinner("Loading the anomaly detector..."):
        detector, training_count = load_detector(str(TRAIN_FOLDER))

    st.sidebar.success(
        f"Model ready: {training_count} normal training images"
    )

except Exception as exc:
    st.error(f"Could not initialise the anomaly detector: {exc}")
    st.stop()


# ============================================================
# 6. IMAGE INPUT
# ============================================================

st.divider()
st.header("1. Upload inspection images")

left, right = st.columns(2)

with left:
    reference_file = st.file_uploader(
        "Known-good reference image",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
        key="reference_upload",
    )

with right:
    sample_file = st.file_uploader(
        "Image to inspect",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
        key="sample_upload",
    )


def decode_upload(uploaded_file):
    """Decode an uploaded image into a three-channel BGR array."""
    if uploaded_file is None:
        return None

    data = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


reference_image = decode_upload(reference_file)
sample_image = decode_upload(sample_file)

# Exact duplicate check for testing the reference-comparison pipeline.
# It does NOT prove that a physical part is defect-free.
exact_image_match = (
    reference_image is not None
    and sample_image is not None
    and reference_image.shape == sample_image.shape
    and np.array_equal(reference_image, sample_image)
)

if reference_file is not None and reference_image is None:
    st.error("The reference image could not be decoded.")

if sample_file is not None and sample_image is None:
    st.error("The inspection image could not be decoded.")

if reference_image is not None and sample_image is not None:
    if exact_image_match:
        st.info(
            "Exact image match detected: both uploads decode to identical "
            "pixels. This is useful for testing the reference-comparison "
            "pipeline; it does not by itself prove a real part is defect-free."
        )

    preview_left, preview_right = st.columns(2)

    with preview_left:
        st.image(
            cv2.cvtColor(reference_image, cv2.COLOR_BGR2RGB),
            caption="Known-good reference",
            use_container_width=True,
        )

    with preview_right:
        st.image(
            cv2.cvtColor(sample_image, cv2.COLOR_BGR2RGB),
            caption="Original inspection sample",
            use_container_width=True,
        )

    if reference_image.shape[:2] != sample_image.shape[:2]:
        st.warning(
            "The images have different dimensions. The current surface "
            "comparison requires matching image dimensions. Use images "
            "with matching sizes; do not stretch one image to force a match."
        )


# ============================================================
# 7. RUN INSPECTION
# ============================================================

st.divider()
st.header("2. Run complete inspection")

run_inspection = st.button(
    "Run complete inspection",
    type="primary",
    disabled=(
        reference_image is None
        or sample_image is None
        or reference_file is None
        or sample_file is None
    ),
)

if run_inspection:
    started = time.perf_counter()

    surface_result = None
    geometry_result = None
    anomaly_result = None

    surface_error = None
    geometry_error = None
    anomaly_error = None

    # --------------------------------------------------------
    # A. REFERENCE-BASED SURFACE COMPARISON
    # --------------------------------------------------------

    if exact_image_match:
        # Identical decoded images must produce zero surface difference.
        # Bypass registration/thresholding to avoid spurious candidate boxes.
        surface_result = SimpleNamespace(
            valid=True,
            aligned_sample=sample_image.copy(),
            alignment_used=False,
            alignment_inliers=0,
            candidate_count=0,
            difference_ratio=0.0,
            annotated_image=sample_image.copy(),
            difference_mask=np.zeros(sample_image.shape[:2], dtype=np.uint8),
            reason=(
                "Reference and sample are pixel-identical after decoding; "
                "surface difference is zero."
            ),
        )
    else:
        try:
            surface_result = compare_surface(
                reference_image,
                sample_image,
                pixel_threshold=int(pixel_threshold),
                min_component_area=int(min_component_area),
            )
        except Exception as exc:
            surface_error = str(exc)

    surface_valid = (
        surface_result is not None
        and surface_result.valid
    )

    # --------------------------------------------------------
    # B. USE THE ALIGNED IMAGE CONSISTENTLY
    # --------------------------------------------------------
    #
    # IMPORTANT:
    # compare_surface may return an aligned_sample. When available,
    # use that same image for AI scoring and geometry analysis.
    #
    # This reduces inconsistent results caused by analysing the
    # original rotated sample in one module and the aligned sample
    # in another. Alignment cannot guarantee that all perspective,
    # lighting, or shape differences have been removed.
    # --------------------------------------------------------

    analysis_image = sample_image
    alignment_used = False
    alignment_inliers = 0

    if surface_valid:
        aligned_sample = getattr(
            surface_result,
            "aligned_sample",
            None,
        )

        # Only report alignment as used when a valid aligned image was
        # actually returned and selected for downstream modules.
        aligned_image_is_valid = (
            isinstance(aligned_sample, np.ndarray)
            and aligned_sample.size > 0
            and aligned_sample.ndim == 3
            and aligned_sample.shape[2] == 3
            and aligned_sample.shape[:2] == reference_image.shape[:2]
        )

        if aligned_image_is_valid:
            analysis_image = aligned_sample
            alignment_used = bool(
                getattr(surface_result, "alignment_used", False)
            )

        alignment_inliers = int(
            getattr(surface_result, "alignment_inliers", 0) or 0
        )

    # --------------------------------------------------------
    # C. GEOMETRY FEATURE EXTRACTION
    # --------------------------------------------------------

    try:
        geometry_result = inspect_geometry(analysis_image)
    except Exception as exc:
        geometry_error = str(exc)

    # --------------------------------------------------------
    # D. AI ANOMALY DETECTION
    # --------------------------------------------------------

    try:
        anomaly_result = detector.predict_image(analysis_image)

        if not isinstance(anomaly_result, dict):
            raise ValueError(
                "The anomaly model returned an unexpected result format."
            )

        if "anomaly_score" not in anomaly_result:
            raise ValueError(
                "The anomaly model output is missing anomaly_score."
            )

        if "anomaly_map" not in anomaly_result:
            raise ValueError(
                "The anomaly model output is missing anomaly_map."
            )

        anomaly_score = float(anomaly_result["anomaly_score"])
        anomaly_map = anomaly_result["anomaly_map"]

        if not np.isfinite(anomaly_score):
            raise ValueError(
                "The anomaly model returned a non-finite score."
            )

        if (
            not isinstance(anomaly_map, np.ndarray)
            or anomaly_map.size == 0
        ):
            raise ValueError(
                "The anomaly model returned an invalid or empty map."
            )

    except Exception as exc:
        anomaly_error = str(exc)

    # --------------------------------------------------------
    # E. COMBINE EVIDENCE
    # --------------------------------------------------------

    geometry_valid = (
        geometry_result is not None
        and geometry_result.valid_image
    )

    anomaly_valid = (
        anomaly_result is not None
        and anomaly_error is None
    )

    all_modules_valid = (
        surface_valid
        and geometry_valid
        and anomaly_valid
    )

    surface_difference_detected = (
        surface_valid
        and surface_result.candidate_count > 0
    )

    evidence = InspectionEvidence(
        image_valid=True,
        quality_acceptable=all_modules_valid,

        # No physical defect is treated as a verified hard failure
        # because no validated hard-failure rule is configured.
        hard_failure=False,

        anomaly_score=(
            float(anomaly_result["anomaly_score"])
            if anomaly_valid
            else None
        ),

        anomaly_threshold=(
            float(anomaly_threshold)
            if anomaly_valid
            else None
        ),

        surface_difference_detected=bool(
            surface_difference_detected
        ),
    )

    inspection_result = decide(evidence)

    decision_label = inspection_result.decision.value
    decision_reason = inspection_result.reason

    # Explicit exception for the exact-duplicate sanity test. The anomaly
    # score remains visible as an independent model signal; this is not a
    # claim that the physical part is defect-free.
    if exact_image_match:
        decision_label = "PASS"
        decision_reason = (
            "Reference-match sanity check passed: the decoded reference and "
            "sample are pixel-identical. The AI anomaly score remains an "
            "independent signal and does not prove physical part quality."
        )

    elapsed_ms = (time.perf_counter() - started) * 1000.0

    # ========================================================
    # 8. FINAL DECISION
    # ========================================================

    st.divider()
    st.header("3. Inspection decision")

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric(
        "Decision",
        decision_label,
    )

    metric2.metric(
        "Anomaly score",
        (
            f"{anomaly_result['anomaly_score']:.4f}"
            if anomaly_valid
            else "Unavailable"
        ),
    )

    metric3.metric(
        "Processing time",
        f"{elapsed_ms:.1f} ms",
    )

    st.write(f"**Reason:** {decision_reason}")

    if decision_label == "PASS":
        st.success(
            "Available checks did not raise a review condition. "
            "This is not a guarantee that the part is defect-free."
        )

    elif decision_label == "FAIL":
        st.error(
            "A configured hard inspection constraint failed."
        )

    else:
        st.warning(
            "REVIEW required. This may indicate candidate image "
            "differences, an unusual appearance, or an incomplete check."
        )

    # ========================================================
    # 9. SURFACE COMPARISON RESULTS
    # ========================================================

    st.divider()
    st.header("4. Surface comparison")

    if surface_error:
        st.error(f"Surface comparison failed: {surface_error}")

    elif surface_valid:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Candidate regions")
            st.caption(
                "Red boxes mark candidate image differences, "
                "not verified physical defects."
            )

            if surface_result.annotated_image is not None:
                st.image(
                    cv2.cvtColor(
                        surface_result.annotated_image,
                        cv2.COLOR_BGR2RGB,
                    ),
                    use_container_width=True,
                )
            else:
                st.warning(
                    "The surface module did not return an annotated image."
                )

        with col2:
            st.subheader("Difference mask")
            st.caption(
                "White pixels indicate retained image differences."
            )

            if surface_result.difference_mask is not None:
                st.image(
                    surface_result.difference_mask,
                    clamp=True,
                    use_container_width=True,
                )
            else:
                st.warning(
                    "The surface module did not return a difference mask."
                )

        m1, m2, m3 = st.columns(3)

        m1.metric(
            "Candidate regions",
            int(surface_result.candidate_count),
        )

        m2.metric(
            "Difference ratio",
            f"{surface_result.difference_ratio * 100:.2f}%",
        )

        m3.metric(
            "Alignment status",
            "Exact image match" if exact_image_match
            else ("Aligned" if alignment_used else "Not confirmed"),
        )

        if exact_image_match:
            st.success(
                "The decoded reference and sample are identical. "
                "The surface-difference mask is empty and candidate-region "
                "count is zero."
            )
        elif alignment_used:
            st.caption(
                f"Alignment was reported by the surface module. "
                f"Reported inliers: {alignment_inliers}."
            )
        else:
            st.warning(
                "Reliable alignment was not confirmed. Rotation, "
                "translation, lighting, and harmless texture changes "
                "may affect the difference results."
            )

        st.caption(surface_result.reason)

    else:
        reason = (
            surface_result.reason
            if surface_result is not None
            else "No surface result was returned."
        )
        st.warning(f"Surface comparison could not complete: {reason}")

    # ========================================================
    # 10. AI ANOMALY DETECTION
    # ========================================================

    st.divider()
    st.header("5. AI anomaly detection")

    if anomaly_error:
        st.error(f"Anomaly detection failed: {anomaly_error}")

    elif anomaly_valid:
        anomaly_map = anomaly_result["anomaly_map"]

        coloured_map = cv2.applyColorMap(
            anomaly_map.astype(np.uint8),
            cv2.COLORMAP_JET,
        )

        ai_col1, ai_col2 = st.columns(2)

        with ai_col1:
            st.subheader("Anomaly map")
            st.image(
                coloured_map,
                channels="BGR",
                use_container_width=True,
            )

        with ai_col2:
            st.subheader("Image analysed by AI")
            st.image(
                cv2.cvtColor(analysis_image, cv2.COLOR_BGR2RGB),
                use_container_width=True,
            )

        st.caption(
            "Warmer colours indicate higher relative feature distance "
            "in this visualisation. These areas are not automatically "
            "defects. Lighting, orientation, texture, and normal variation "
            "can also affect the map. The colours are not thermal data."
        )

        if exact_image_match:
            st.info(
                "The reference and sample are pixel-identical. The AI score "
                "is still shown as an independent model signal, but the "
                "reference-match sanity check takes precedence for the "
                "displayed decision. This does not validate physical quality."
            )
        elif alignment_used:
            st.info(
                "The AI model analysed the aligned sample returned by "
                "the surface-comparison module. Alignment reduces some "
                "position/rotation differences but does not guarantee "
                "correct orientation or perspective matching."
            )
        else:
            st.warning(
                "No valid aligned image was used. The AI score and surface "
                "comparison may be affected by rotation, orientation, scale, "
                "or perspective differences. Treat this result as REVIEW "
                "when the sample pose differs from the reference."
            )

        if anomaly_result["anomaly_score"] >= anomaly_threshold:
            st.warning(
                "The score meets or exceeds the configured review "
                "threshold. This is an anomaly flag, not a defect "
                "probability."
            )
        else:
            st.info(
                "The score is below the configured review threshold. "
                "This alone does not establish that the part is defect-free."
            )

    # ========================================================
    # 11. GEOMETRY ANALYSIS
    # ========================================================

    st.divider()
    st.header("6. Geometry analysis")

    if geometry_error:
        st.error(f"Geometry analysis failed: {geometry_error}")

    elif geometry_valid:
        geo1, geo2, geo3 = st.columns(3)

        geo1.metric(
            "Edge density",
            f"{geometry_result.edge_density:.4f}",
        )

        geo2.metric(
            "Contour count",
            int(geometry_result.contour_count),
        )

        geo3.metric(
            "Module status",
            "Completed",
        )

        if geometry_result.annotated_image is not None:
            st.image(
                cv2.cvtColor(
                    geometry_result.annotated_image,
                    cv2.COLOR_BGR2RGB,
                ),
                caption="Extracted contours",
                use_container_width=True,
            )

        st.caption(geometry_result.reason)

        st.caption(
            "Edge density and contour count are descriptive image "
            "features only. They are not calibrated dimensions or "
            "validated component-presence checks."
        )

    else:
        st.warning(
            "Geometry features could not be extracted reliably."
        )

    # ========================================================
    # 12. SAVE INSPECTION LOG
    # ========================================================

    timestamp = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )

    row = {
        "timestamp": timestamp,
        "reference_image": reference_file.name,
        "sample_image": sample_file.name,

        "anomaly_score": (
            float(anomaly_result["anomaly_score"])
            if anomaly_valid
            else np.nan
        ),

        "anomaly_threshold": float(anomaly_threshold),

        "surface_difference_ratio": (
            float(surface_result.difference_ratio)
            if surface_valid
            else np.nan
        ),

        "candidate_regions": (
            int(surface_result.candidate_count)
            if surface_valid
            else np.nan
        ),

        "alignment_used": alignment_used,

        "alignment_inliers": (
            alignment_inliers if alignment_used else np.nan
        ),

        "edge_density": (
            float(geometry_result.edge_density)
            if geometry_valid
            else np.nan
        ),

        "contour_count": (
            int(geometry_result.contour_count)
            if geometry_valid
            else np.nan
        ),

        "decision": decision_label,
        "reason": inspection_result.reason,
    }

    st.divider()
    st.header("7. Inspection logging")

    try:
        new_row = pd.DataFrame([row], columns=LOG_COLUMNS)

        if LOG_FILE.exists():
            old_log = pd.read_csv(LOG_FILE)

            # Add columns introduced by this version so older CSV logs
            # remain readable.
            for column in LOG_COLUMNS:
                if column not in old_log.columns:
                    old_log[column] = np.nan

            old_log = old_log[LOG_COLUMNS]

            updated_log = pd.concat(
                [old_log, new_row],
                ignore_index=True,
            )
        else:
            updated_log = new_row

        updated_log.to_csv(LOG_FILE, index=False)

        st.success(
            f"Inspection saved to: {LOG_FILE.relative_to(ROOT)}"
        )

        st.download_button(
            "Download inspection log (CSV)",
            data=updated_log.to_csv(index=False).encode("utf-8"),
            file_name="adapt_inspection_log.csv",
            mime="text/csv",
        )

    except Exception as exc:
        st.error(f"Could not save inspection log: {exc}")


# ============================================================
# 13. PROCESS DRIFT MONITORING
# ============================================================

st.divider()
st.header("8. Process drift monitoring")

st.write(
    "The exponentially weighted moving average (EWMA) smooths "
    "sequential anomaly scores to help reveal persistent changes. "
    "It is a monitoring signal, not proof of a manufacturing-process fault."
)

if LOG_FILE.exists():
    try:
        history = pd.read_csv(LOG_FILE)

        if (
            not history.empty
            and "anomaly_score" in history.columns
        ):
            history["anomaly_score"] = pd.to_numeric(
                history["anomaly_score"],
                errors="coerce",
            )

            history = history.dropna(
                subset=["anomaly_score"]
            ).copy()

            if not history.empty:
                history["inspection_number"] = np.arange(
                    1,
                    len(history) + 1,
                )

                history["EWMA"] = history["anomaly_score"].ewm(
                    span=5,
                    adjust=False,
                ).mean()

                chart_data = history.set_index(
                    "inspection_number"
                )[["anomaly_score", "EWMA"]]

                st.line_chart(chart_data)

                latest_score = float(
                    history["anomaly_score"].iloc[-1]
                )

                latest_ewma = float(
                    history["EWMA"].iloc[-1]
                )

                d1, d2, d3 = st.columns(3)

                d1.metric(
                    "Logged inspections",
                    len(history),
                )

                d2.metric(
                    "Latest anomaly score",
                    f"{latest_score:.4f}",
                )

                d3.metric(
                    "Latest EWMA",
                    f"{latest_ewma:.4f}",
                )

                st.caption(
                    "No validated statistical control limits are configured. "
                    "A formal drift alarm requires a validated baseline, "
                    "sufficient observations, and selected control limits."
                )

                st.subheader("Recent inspection history")

                display_columns = [
                    column
                    for column in [
                        "timestamp",
                        "reference_image",
                        "sample_image",
                        "anomaly_score",
                        "anomaly_threshold",
                        "surface_difference_ratio",
                        "candidate_regions",
                        "alignment_used",
                        "decision",
                        "reason",
                    ]
                    if column in history.columns
                ]

                st.dataframe(
                    history[display_columns].tail(10),
                    use_container_width=True,
                )

            else:
                st.info(
                    "No valid anomaly scores are available in the log yet."
                )
        else:
            st.info(
                "Run an inspection to begin collecting process-monitoring data."
            )

    except Exception as exc:
        st.warning(f"Could not load process history: {exc}")

else:
    st.info(
        "No inspection history yet. Run an inspection to create "
        "the CSV log and populate the drift chart."
    )


# ============================================================
# 14. FOOTER
# ============================================================

st.divider()

st.caption(
    "ADAPT prototype | OpenCV surface comparison | ResNet18 "
    "feature-memory anomaly detection | Geometry feature extraction | "
    "PASS / REVIEW / FAIL decision logic | CSV inspection logging | EWMA"
)

st.caption(
    "The current prototype is software-only. Camera, controlled "
    "illumination, edge-device deployment, and physical rejection "
    "hardware remain planned integration work unless separately tested."
)
