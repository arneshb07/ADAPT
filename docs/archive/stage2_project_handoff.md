# Historical Stage 2 project handoff

Technical portions only, reproduced from the user-provided handoff; status statements are historical and superseded by the Stage 3 evidence summary where applicable.

# PART 1 — PROJECT IDENTITY

**Project name:** ADAPT  
**Full form:** Automated Defect Analysis and Process Tracking  
**Competition:** Vishwakarma Awards 2026–27  
**Current stage:** Stage 2  
**Project type:** Software-only computer-vision and quality-inspection prototype  
**Main interface:** Python + Streamlit dashboard  
**Primary application:** Visual inspection and anomaly screening of manufactured components  
**Current dataset:** MVTec AD — metal_nut category

The earlier Stage 1 descriptive framing was:

**Adaptive Edge Vision Inspection & Process Drift Monitoring**

The central idea of ADAPT is to create a modular visual-inspection workflow that combines:
1. Reference-to-sample image comparison using OpenCV.
2. Feature-distance anomaly screening using a ResNet18-based model.
3. Basic geometry/image-feature signals.
4. A cautious PASS / REVIEW / FAIL decision mechanism.
5. Inspection-history logging.
6. An EWMA-style anomaly-score trend visualization.

### Core problem being addressed

Manual visual inspection can vary between operators and operating conditions. Fixed image thresholds can react to lighting, orientation, positioning, texture, and acceptable production variation. Defect examples may also be rare or poorly labelled, making conventional supervised learning difficult.

ADAPT attempts to provide a more structured and traceable inspection workflow by combining different image-based signals and recording the resulting inspection decisions.

### Intended beneficiaries

- Small and medium-sized manufacturers.
- Contract assembly units.
- Small-batch production teams.
- Quality inspectors.
- Educational and training-based manufacturing environments.

These are intended users, not confirmed customers or deployed users.

### Important scope limitation

The current demonstration uses MVTec AD metal-nut images. It does not establish that the system works reliably on all manufacturing components, all defect types, or a real production line.

---

# PART 2 — WHAT HAS ACTUALLY BEEN IMPLEMENTED

The current Stage 2 deliverable is a **software-only prototype running on a computer**.

The implementation includes a Streamlit dashboard and several Python modules.

### Known project structure

- `app.py` — Streamlit user interface, input controls, pipeline orchestration, result display, and inspection logging.
- `src/anomaly_model.py` — ResNet18-based feature extraction and feature-distance anomaly detection.
- `src/surface_inspection.py` — OpenCV reference/sample image comparison.
- `src/geometry_checks.py` — Basic geometry and image-feature signals.
- `src/decision_engine.py` — Evidence combination and PASS / REVIEW / FAIL decision.
- `src/image_input.py` — Image-input handling.
- Test files and supporting configuration/data directories also exist.

Always inspect the actual repository before making assumptions about the current contents or changing code.

### Implemented workflow

The intended current software workflow is:

1. User supplies a reference image and an inspection sample.
2. The application loads/caches the anomaly detector.
3. The detector builds a feature bank using normal training images.
4. OpenCV compares the reference and sample images.
5. Image differences are converted into a difference mask and candidate regions.
6. The ResNet18 feature-distance detector generates an anomaly score and visual anomaly map.
7. Basic geometry/image features are extracted where implemented.
8. The decision engine combines available evidence.
9. The application displays PASS / REVIEW / FAIL with a reason.
10. The inspection result is saved in the inspection log.
11. The dashboard displays inspection history and an EWMA-style score trend.

### Technology stack

The known implementation uses:

- Python
- Streamlit
- OpenCV
- PyTorch
- torchvision
- ResNet18
- NumPy
- pandas
- pytest

The current demonstration uses CPU inference.

The previously recorded development environment was Windows, VS Code, a Python virtual environment, and Python 3.12.10. Verify the active environment before documenting versions.

---

# PART 3 — TECHNICAL DETAILS OF EACH MODULE

## 3.1 OpenCV surface comparison

The surface-inspection module compares a reference image with a sample image.

Its functions include:
- Reference/sample comparison.
- Image alignment where available.
- Pixel-difference thresholding.
- Difference-mask generation.
- Candidate-region extraction.
- Filtering small connected regions using a minimum-area threshold.
- Surface-difference ratio calculation.

Known dashboard settings:
- Surface pixel threshold: default 25.
- Minimum candidate area: default 100 pixels.

Examples previously observed:
- One image/configuration produced 9 candidate regions and a 5.63% difference ratio.
- Another produced 33 regions and a 32.35% difference ratio.
- An earlier comparison had a difference ratio of 0.2161 and produced varying candidate-region counts across logged runs.

These are individual image/configuration results, not accuracy metrics or confirmed physical defect counts.

**Important:** OpenCV candidate boxes indicate image differences. They do not prove that a physical defect exists.

Pose, alignment, illumination, texture, and thresholds can change the output.

## 3.2 ResNet18 anomaly detection

The anomaly-detection module uses a ResNet18-based feature-extraction approach.

Known behaviour:
- It builds a feature bank from normal training images.
- It computes feature-distance anomaly scores.
- It produces an anomaly map/visualization.

Previously recorded training data:
- 220 normal images from the MVTec AD metal_nut training set.

Important technical interpretation:
- The anomaly score is a feature-distance signal.
- It is not a calibrated probability.
- A high score does not automatically prove a physical defect.
- Warmer colours in the anomaly map represent relatively higher feature distance; they are not thermal measurements.

**Known limitation:** The current anomaly map is broad and diffuse. It does not reliably localize the exact physical defect.

Do not artificially sharpen, redraw, or modify the anomaly map to make the localization appear better than the actual model output.

## 3.3 Geometry checks

A basic geometry/image-feature module exists.

Known features include:
- Edge density.
- Contour count.

These signals provide additional image context.

Do not claim calibrated dimensional metrology, robust tolerance checking, validated missing-component detection, or industrial-grade pose estimation unless the source code and tests demonstrate those capabilities.

## 3.4 Decision engine

The decision engine is in:

`src/decision_engine.py`

Known interface names:
- `InspectionEvidence`
- `decide`

It produces one of three decisions:

- PASS
- REVIEW
- FAIL

The intention is to combine available evidence and provide a reason for the decision.

The REVIEW state is particularly important because ambiguous cases should not automatically be treated as acceptable or defective.

The decision mechanism is not industrially validated. Do not describe it as a certified production-control system.

## 3.5 Inspection logging

The previously recorded CSV log path is:

`data/outputs/inspection_log.csv`

Verify this path in the current repository before relying on it.

The saved app excerpt defined these fields:

- `timestamp`
- `reference_image`
- `sample_image`
- `anomaly_score`
- `anomaly_threshold`
- `surface_difference_ratio`
- `candidate_regions`
- `alignment_used`
- `alignment_inliers`
- `edge_density`
- `contour_count`
- `decision`
- `reason`

## 3.6 EWMA-style trend monitoring

The dashboard includes inspection history and an EWMA-style anomaly-score trend.

A previous screenshot showed 25 logged inspections.

This demonstrates a history/trend visualization, not validated industrial statistical process control.

Not established:
- Validated control limits.
- False-alarm rates.
- Reliable drift-detection lead time.
- Proven reduction in affected products.
- Validated automatic reference updating.

Describe it as an EWMA-style trend visualization or process-monitoring feature, not as proven industrial drift detection.

---

# PART 4 — DATASET AND PREVIOUSLY REPORTED RESULTS

### Dataset

MVTec AD — metal_nut category.

Previously recorded local path:

`data/raw/mvtec-ad-metal-nut/metal_nut/`

Previously recorded training set:
- 220 normal images in `train/good`.

Previously recorded test set:
- 115 images.

Previously recorded class distribution:

| Class | Images |
|---|---:|
| bent | 25 |
| color | 22 |
| flip | 23 |
| good | 22 |
| scratch | 23 |
| Total | 115 |

Verify actual dataset folders and counts before citing them in a final submission.

### Previously reported model metrics

An earlier discussion reported:

- ROC-AUC: 0.9795
- Average Precision: 0.9954
- Test images: 115

However, the evaluation script, aggregation method, label handling, split, and leakage controls have not been sufficiently verified.

**These metrics must be reproduced before being presented as established results.**

The correct approach is:
1. Inspect the actual evaluation script.
2. Confirm the test split and labels.
3. Check that there is no data leakage.
4. Confirm whether metrics are image-level or pixel-level.
5. Re-run the evaluation.
6. Save the exact command and output.
7. Report per-class results where possible.

If the metrics cannot be reproduced reliably, remove them from the official presentation rather than presenting them as confirmed results.

### Previously reported test status

An earlier run reportedly showed:

**14 tests passed.**

A compile check reportedly succeeded as well.

These results need to be rerun using the current code before final submission. Passing unit tests does not establish industrial accuracy.

### Previously observed runtime

One dashboard example showed:

- Decision: REVIEW
- Anomaly score: 0.7716
- Processing time: 2406.9 ms
- Approximately 2.41 seconds

This is one example, not an average runtime or a guaranteed latency.

Do not claim that the latency target has been achieved based on this one result.

### Stage 1 performance targets

The Stage 1 proposal listed:

| Metric | Target |
|---|---:|
| Latency | <2 seconds per part |
| Throughput | 20+ parts per minute |
| False acceptance | <2% |
| False rejection | <5% |
| Repeatability | ≥95% |

These are targets, not achieved results.

Current evidence:
- One example runtime was approximately 2.41 seconds.
- Average runtime is unmeasured.
- Physical throughput is unmeasured.
- False acceptance and false rejection are unmeasured.
- Repeatability is unmeasured.

Never convert these targets into achieved results.

---

# PART 5 — WHAT HAS NOT BEEN BUILT

This is one of the most important parts of the project context.

**ADAPT is currently software-only.**

The Stage 1 concept proposed a physical inspection cell, but the following were not built or integrated in the Stage 2 prototype:

- Physical inspection camera or industrial optics.
- Controlled-lighting enclosure.
- Conveyor or indexed mechanical fixture.
- Trigger sensor or production-line sensor integration.
- Raspberry Pi or dedicated edge-compute deployment.
- ESP32 integration for the ADAPT inspection cell.
- Servo diverter or reject actuator.
- Complete physical electrical circuit.
- Verified physical-cell BOM.
- CAD assembly.
- FEA or mechanical stress validation.
- Live production-line testing.
- Formal safety certification.
- Production-grade controlled normal-reference updating.

The earlier Stage 1 architecture included a Raspberry Pi, ESP32, camera, LED lighting, trigger sensor, fixture/conveyor, servo diverter, and display as proposed concepts.

They must not be described as implemented, procured, fabricated, or validated.

A concept diagram is not proof of hardware implementation.

---

# PART 6 — PROPOSED FUTURE PHYSICAL ARCHITECTURE

The proposed future inspection-cell sequence is:

1. Part reaches a fixed inspection position.
2. Trigger detects that the part is ready.
3. Camera captures the part under controlled lighting.
4. Image registration normalizes the position.
5. Geometry/presence/orientation checks run.
6. Visual anomaly analysis runs.
7. Evidence is combined.
8. Decision engine returns PASS / REVIEW / FAIL.
9. Result is logged.
10. A reject actuator may divert failed parts only after validation and risk review.

Potential future components:
- Camera and lens.
- LED/diffuse lighting.
- Raspberry Pi or another local compute platform.
- ESP32, if justified by the final design.
- Photoelectric trigger sensor.
- Fixture/conveyor/indexing mechanism.
- Servo diverter or reject actuator.
- Local display.

All of these remain proposed until exact models, interfaces, ratings, procurement, and integration are verified.

### Current versus proposed boundary

**Current:** Image files are supplied through the Streamlit dashboard and processed by the software pipeline.

**Future:** Camera capture, trigger, fixture, controlled lighting, edge deployment, and physical rejection.

Keep this distinction visible in all future architecture diagrams and presentations.

---

# PART 7 — IMPORTANT LIMITATIONS AND HONEST TECHNICAL CLAIMS

The following limitations were identified during development and the Stage 2 PPT review:

1. **Diffuse anomaly map:** The current anomaly map does not reliably localize physical defects.
2. **Pose sensitivity:** Image alignment and part orientation can affect results.
3. **Lighting sensitivity:** Lighting variation can create image differences.
4. **Uncalibrated thresholds:** The anomaly threshold is demonstrational and requires calibration on a separate validation set.
5. **Decision validation:** PASS / REVIEW / FAIL logic is not industrially validated.
6. **Geometry limitations:** Basic edge density and contour count do not constitute precision dimensional inspection.
7. **Metric reproducibility:** Previously reported ROC-AUC and AP require reproducible evaluation.
8. **Runtime:** Only an example runtime is available, not a statistically meaningful average.
9. **Process monitoring:** EWMA-style visualization has not been validated as industrial drift detection.
10. **Hardware:** No physical inspection cell has been built.
11. **Production readiness:** No live production-line validation or formal safety certification exists.

The app also warns that image differences, anomaly scores, and geometric features are inspection signals, not proof of a physical defect.

### Thresholds previously seen in the dashboard

- Surface pixel threshold: default 25.
- Minimum candidate area: default 100 pixels.
- Anomaly review threshold: default 0.30.

The anomaly threshold is demonstrational and must be calibrated on a separate validation set.

---

# PART 8 — VISHWAKARMA STAGE 2 PRESENTATION

The latest presentation file discussed and reviewed was:

`ADAPT_Vishwakarma_Stage2_Submission.pptx`

It contains 16 slides.

The project also has a detailed context document:

`ADAPT_Vishwakarma_Stage2_Full_Context.md`

The presentation was reviewed for technical accuracy and submission readiness.

### Overall review conclusion

The presentation is technically transparent and broadly consistent with the implemented software work. It correctly distinguishes software implementation from proposed hardware.

However, the reviewed version was **not considered fully ready for submission** because some placeholders and verification tasks remained.

### Slide-by-slide review

**Slide 1 — Cover**
- ADAPT: Automated Defect Analysis and Process Tracking.
- Computer Vision & Smart Quality Inspection track was written in the deck.
- Verify the exact officially registered track before submission.
- Verify Team ID and other official details.

**Slide 2 — Problem and overview**
- Describes manual visual-inspection problems.
- Explains the ADAPT workflow and intended beneficiaries.
- Mentions 220 normal images, three inspection signals, three decision states, and 25 logged inspections.
- Scope is limited to MVTec AD metal-nut images.
- Beneficiaries are intended users, not confirmed customers.

**Slide 3 — Before state**
- Describes the existing/manual inspection problem.
- Baseline metrics are unmeasured.
- Image-difference examples must not be presented as confirmed defects.

**Slide 4 — After state**
- Shows the software workflow.
- One example: REVIEW, score 0.7716, runtime 2406.9 ms.
- Correctly compares Stage 1 targets with current evidence.
- Keep the runtime labelled as one example, not average performance.

**Slide 5 — System architecture**
- Separates the implemented software pipeline from the proposed physical cell.
- CSV logging and disabled actuator concept are described.
- Ensure future hardware is clearly marked as proposed/not built.

**Slide 6 — Specifications and hardware selection**
- Software-only status is disclosed.
- No microcontroller, motor driver, sensor, or fieldbus is integrated.
- Threshold values are described as demonstrational.
- Verify technical values against the current source code.

**Slide 7 — CAD/mechanical specifications**
- Correctly states that CAD and physical fabrication have not been completed.
- No CAD assembly, FEA, dimensions, or selected material should be claimed.
- If a conceptual visual is included, label it “Concept only — not fabricated.”

**Slide 8 — Electronics and BOM**
- Correctly describes the circuit as not built.
- Proposed BOM must remain clearly marked as proposed.
- Approximately ₹30,000 was mentioned as a Stage 1 target, not a verified quotation.
- Do not invent component prices, ratings, or suppliers.

**Slide 9 — Work-in-progress evidence**
- Shows genuine software-prototype evidence.
- Includes the REVIEW example and dashboard/history.
- Verify every screenshot and displayed number against the actual app.
- Difference boxes are not confirmed defects.
- EWMA is not validated drift detection.
- Team/lab photos were still to be added if required.

**Slide 10 — Iterations and repository**
This was one of the most important unfinished slides.

The reviewed version contained placeholders:
- `Repository: [insert verified, accessible URL]`
- Team/lab photos and ID badges `[to be added]`
- Faculty review photo `[to be added]`
- Institutional sign-off/mentor details `[to be added if mentor attached]`

It also stated that 14 tests passed in an earlier run and needed to be rerun.

Resolve all placeholders that are mandatory. Never invent a repository URL, mentor approval, team photo, or sign-off.

**Slide 11 — Safety and FMEA**
- Correctly says no physical hardware is built.
- Describes proposed safeguards and risks.
- Do not claim formal standards compliance or safety certification.

**Slide 12 — Four-month plan**
- Future work only.
- Do not describe planned fabrication or validation as completed work.

**Slide 13 — Technical bottlenecks**
- Correctly mentions diffuse anomaly maps, pose/lighting sensitivity, uncalibrated thresholds, unverified ROC-AUC/AP, and software-only limitations.
- It is important to preserve these honest limitations.
- Reproduce the reported metrics or remove them from the final deck.

**Slide 14 — Proposed solutions and mitigation**
- Describes proposed improvements and a verification plan.
- Keep all future actions labelled as proposals.

**Slide 15 — References**
- Includes MVTec AD, OpenCV, PyTorch, ResNet, Streamlit, prior art, and standards.
- Verify that each reference supports something actually used.
- Add working links and access dates if required.
- Verify the MVTec dataset licence before submission.
- Add the verified ADAPT repository reference.

**Slide 16 — Image sources**
- Prototype screenshots and MVTec metal-nut images are referenced.
- The MVTec licence was marked for re-checking.
- No lab photos were included at the time of review.
- Ensure all external image sources are correctly attributed.

### Main fixes identified in the PPT review

1. Resolve the repository URL placeholder.
2. Rerun the test suite and update the old “14 tests passed” statement.
3. Reproduce ROC-AUC 0.9795 and AP 0.9954 with a documented evaluation, or remove them.
4. Check that the example score and runtime match the actual dashboard.
5. Add genuine team/lab/mentor evidence only if required and available.
6. Verify official team ID, track, mentor and institutional information.
7. Verify all references, links, access dates and dataset licence.
8. Inspect the exported PPT/PDF for layout issues and remaining placeholders.
9. Check the official Stage 2 submission checklist for mandatory evidence.

**Previous verdict:** The deck was largely accurate and technically credible, but the exact reviewed version should not be treated as fully finalized until the outstanding checks are resolved.

The PPT was reviewed from its contents. The application and all tests were not independently rerun during that review, so do not treat the PPT review as a code-level certification.

---

# PART 9 — PROPOSED ROADMAP

The following four-month roadmap was included as future work, not completed work.

**Month 1 — Stabilize software**
- Improve image registration.
- Improve anomaly-map localization.
- Freeze evaluation split.
- Rerun tests.

**Month 2 — Validate performance**
- Prepare labelled validation samples.
- Measure per-class performance.
- Measure false acceptance and false rejection.
- Measure repeatability.
- Record runtime across multiple images.

**Month 3 — Design physical bench cell**
- Specify camera, lens and lighting.
- Design fixture.
- Select compute platform.
- Verify BOM and prices.
- Complete risk review.

**Month 4 — Integrate and trial**
- Build the controlled bench setup.
- Run supervised trials.
- Document failures and results.
- Keep actuation disabled until adequately validated.

This roadmap is a proposal. Confirm actual dates and available resources before turning it into a committed schedule.

---

# PART 10 — SCREENSHOTS AND VISUAL EVIDENCE

The project assets previously included a screenshot collection and dashboard captures.

Known screenshot types:
1. Dashboard overview.
2. Reference/sample input.
3. Decision summary.
4. OpenCV candidate-region output.
5. Anomaly-map output.
6. Earlier baseline visualization.
7. EWMA/anomaly-score trend.
8. Recent inspection records.

A previous dashboard screenshot showed:
- Decision: REVIEW.
- Anomaly score: 0.7716.
- Processing time: 2406.9 ms.

A previous history screenshot showed 25 logged inspections.

Other comparison screenshots showed:
- 9 candidate regions and 5.63% difference ratio.
- 33 candidate regions and 32.35% difference ratio.

These are individual examples and must not be presented as general performance metrics.

Cropping and resizing genuine screenshots for presentation is acceptable if the displayed data remain unchanged. Do not alter anomaly maps or output values to make the model look better.

---

