# ADAPT — Automated Defect Analysis and Process Tracking

**Vishwakarma Awards 2026–27 | Stage 3 software prototype**

ADAPT combines CPU-based computer vision and anomaly screening with a Streamlit inspection dashboard, a virtual conveyor and traceable quality records. This repository assembles the team-shared source exports, Stage 3 phase upgrades and recorded development evidence into a reproducible submission package. Packaging and documentation are distinct from the original development and measured laptop runs. It does not claim a deployed or physically assembled inspection cell.

![Proposed Raspberry Pi 5 hardware architecture](assets/adapt_hardware_architecture.png)

## What works

- Hybrid image screening using multi-layer ResNet18, a foreground-aware feature bank, repaired foreground segmentation, geometry and LAB colour measurements.
- Separate normal-image calibration, calibrated candidate defect overlay and binary pixel mask.
- Dataset replay, external image upload, simulated sensor/camera triggering, virtual conveyor sorting, CSV export and event log.
- Software interlock and simulated stop/jam/camera fault recovery; physical safety not validated.
- A dedicated proposed hardware-architecture view (Raspberry Pi 5, camera, sensor, drivers and actuator). No GPIO/camera integration is included.
- The original Stage 2 dashboard includes an EWMA-style trend display; industrial drift detection is not validated.

## Reproduced results

| Development benchmark | Measured result |
|---|---:|
| Normal images fitted / calibrated | 176 / 44 |
| Development images | 115 |
| Defective images flagged | 81/93 (87.10% sensitivity) |
| Normal images passed | 15/22 (68.18% specificity) |
| Defective images passed | 12/93 (12.90% false acceptance) |
| Median / p95 core inspection time | 38.30 / 42.28 ms |
| Repaired AI-only ROC-AUC | 0.9037 |
| Virtual conveyor batch | 25 images, 9 PASS, 16 REVIEW |

The development set was used repeatedly for model selection. These are not independent industrial test results. Timing is laptop software processing, excluding model fit, file loading, optional alignment (benchmark) and physical motion. PASS means an experimental screening outcome, not production release. External inputs always route to manual REVIEW; FAIL remains reserved. Five of the 9 PASS decisions in the 25-image replay are missed defects.

## Quick start

Use a Python 3.12 environment. Install compatible CPU PyTorch/torchvision builds for your platform if necessary, then install the remaining requirements. ResNet18 pretrained weights may be downloaded on the first model initialization.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q -p no:cacheprovider
python -m streamlit run hybrid_conveyor_demo.py
```

Download the dataset separately and follow [dataset setup](data/README.md). In the dashboard select **Live inspection**, fit/calibrate the model, choose dataset replay, initialize a batch and start automatic replay. Select **Hardware architecture** to view the proposed physical design. For an external image, select upload mode and retain manual review.

## Reproduce the evidence

```powershell
python evaluate_anomaly.py
python accuracy_audit.py
python accuracy_feature_experiment.py
python accuracy_memory_experiment.py
python accuracy_shape_color_experiment.py
python accuracy_localization_audit.py
python accuracy_foreground_experiment.py
python accuracy_alignment_experiment.py
python hybrid_inspection.py
```

Run the accuracy experiments in order, since some reuse earlier reports stored in the system temporary directory. The historical evaluator writes to the project output directory; on a Windows/OneDrive file-write error, use the temporary output workaround documented in [reproduction notes](docs/REPRODUCTION.md).

## Project documentation and evidence

- [Technical project report and limitations](docs/PROJECT_REPORT.md)
- [Evidence index](evidence/README.md) and [experiment reports](evidence/experiments/)
- [Dashboard and terminal screenshots](evidence/screenshots/)
- [Localization comparisons](evidence/localization/)
- [Proposed architecture](assets/adapt_hardware_architecture.svg)
- [Reproduction notes](docs/REPRODUCTION.md)
- [Final demo recording script](docs/DEMO_SCRIPT.md)
- [Historical Stage 2 context](docs/archive/stage2_project_handoff.md)

## Scope and publication

This is an engineering development prototype, not a certified inspection or safety system. Raspberry Pi deployment, actual camera capture, physical fabrication and lab/field validation remain unverified. The Stage 3 template requires physical evidence; software replay cannot substitute for that requirement without organizer approval. The Stage 3 presentation and demonstration video are submitted separately through the competition submission materials; they are not hosted in this repository. The evidence folder records both the 31-test team-laptop run and the 43-test packaging check, which are separate environments. Review third-party image rights, privacy and any IP implications before further public distribution. No open-source licence is asserted without team approval.
