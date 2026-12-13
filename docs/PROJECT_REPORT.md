# ADAPT technical project report

## Problem and approach

Manual visual inspection is susceptible to operator variation, lighting, part pose and normal texture differences. ADAPT explores a structured hybrid quality-screening workflow for the MVTec metal_nut component type. The original Stage 2 implementation used OpenCV surface comparison, ResNet18 patch-distance anomaly detection, geometry features, a decision engine and history/EWMA-style logging. Stage 3 adds a virtual inspection cell and experimental improvements, while retaining the original code.

## Architecture

Image file → validation and preprocessing → repaired foreground-aware AI, shape and LAB colour branches → normal-calibrated joint screening → development PASS or REVIEW → virtual sorting, session CSV and event log. Optional silhouette-initialized ECC registration and pixel residuals are supplementary evidence. Candidate overlay is not a confirmed physical defect. Missing required measurements and every external upload route to REVIEW. Virtual stop/fault actions work at software event boundaries, not as a safety-rated emergency stop.

## Development evidence

| Experiment | Key observed result |
|---|---|
| Full 220-image fitting anomaly baseline | ROC-AUC 0.8578, AP 0.9671 (115 development images) |
| 176 fit / 44 normal calibration audit | Raw ROC-AUC 0.8529; 40/115 original alignment confirmations unavailable |
| Multi-layer features | ROC-AUC 0.8705; 20/93 missed at calibrated threshold |
| Foreground-aware bank | ROC-AUC 0.8861; 19/93 missed, 6/22 good flagged |
| Geometry/colour experiment | AI + shape 11/93 missed; 9/22 good flagged (earlier AI) |
| Localization audit | Normal false-highlight fraction 8.39% relative vs 0.52% calibrated; calibrated mean IoU 19.00% |
| Foreground repair | AI ROC-AUC 0.9037; 18/93 missed, 4/22 good flagged; mean calibrated IoU 23.72% |
| Alignment experiment | 76/115 to 114/115 accepted registrations on standardized 384 canvas; no ground-truth geometric verification |
| Consolidated hybrid | 81/93 defect images flagged, 15/22 normal passed; 38.30 ms median and 42.28 ms p95 core laptop processing |
| Virtual conveyor | 25 processed: 9 PASS, 16 REVIEW; 15/20 defective flagged and 4/5 normal passed |
| External screw upload | One unfamiliar component processed and routed REVIEW; unreliable overlay and unavailable geometry/colour scores |

All figures above are development comparisons from the accompanying reports and user screenshots, not independent final validation. The initially reported ROC-AUC 0.9795/AP 0.9954 were not reproduced and are not current claims. Alignment acceptance is a proxy. Calibration uses held-out normals; repeated inspection of the same defect set creates model-selection bias.

### Consolidated benchmark breakdown

| Class | Total | PASS | REVIEW |
|---|---:|---:|---:|
| Bent | 25 | 1 | 24 |
| Color | 22 | 5 | 17 |
| Flip | 23 | 0 | 23 |
| Good | 22 | 15 | 7 |
| Scratch | 23 | 6 | 17 |
| Total | 115 | 27 | 88 |

One bent sample had an unavailable silhouette measurement and was routed REVIEW; this is a conservative screening outcome, not confirmed localization. The 12/93 missed defects and 7/22 good images flagged exceed the earlier targets of <2% false acceptance and <5% false rejection. Repeatability and physical throughput remain unmeasured.

## Physical implementation proposal

Raspberry Pi 5 and Raspberry Pi camera are the selected proposed compute/capture platform. The architecture includes a presence sensor, conveyor motor driver, sorting actuator interface, separate actuator power and independent physical safety interlock. Exact sensor, camera, motor, driver, power ratings and pinout have not been confirmed. GPIO is not a motor power output; appropriate 3.3 V-compatible interfaces and protection must be selected before implementation. The provided figure is system-level only. No verified physical assembly, Raspberry Pi inference benchmark, field/lab validation or certified safety claims.

## Next validation steps

Freeze the development screening policy before collecting independent images. Acquire the same component type with controlled camera pose/lighting, reserve independent labelled test images, test normal and defect classes, investigate false accepts and false rejects, and measure localization and timing. Establish separate component profiles for new geometries and adaptive foreground segmentation for different backgrounds. Only after validated camera/edge performance and electrical/mechanical risk review should actual sorting be enabled. Organizer approval or physical testing is still required where mandated by submission rules.
