# Final demonstration script (under 120 seconds)

Record the actual dashboard, not a mockup. Fit/calibrate before recording, select Good, Bent and Scratch with two images per category, optionally disable alignment evidence and set a 0.5 s virtual interval. Verify both PASS and REVIEW in rehearsal. Show the hardware architecture before starting a replay or after it ends.

| Time | Screen action and spoken explanation |
|---|---|
| 00:00–00:12 | Show dashboard. Hello everyone. We are presenting ADAPT, Automated Defect Analysis and Process Tracking, a prototype designed to make industrial quality screening more consistent and traceable. |
| 00:12–00:29 | Select Hardware architecture. For our proposed physical implementation, we have selected the Raspberry Pi 5 and its camera. A presence sensor, motor driver and sorting actuator would connect the inspection decisions to physical conveyor automation. |
| 00:29–00:42 | Switch to Live inspection. Our working software dashboard uses an AI model fitted on 176 known-good component images and calibrated on another 44 normal images. |
| 00:42–01:05 | Initialize and start replay. As the virtual conveyor moves, a simulated sensor stops the belt at the inspection station and triggers image loading. The actual inspection engine processes the image and virtually routes the component to the development accept bin or manual review. |
| 01:05–01:24 | Show overlay and scores. ADAPT combines multi-layer ResNet18 anomaly detection, geometry measurements and colour analysis. The dashboard displays the original image, candidate defect regions and calibrated pixel mask to support operator review. |
| 01:24–01:40 | Show results and CSV export. Each result records inspection time, scores, decision and destination. Our 115-image development benchmark flagged 87.1 percent of defective samples, with a median core laptop inspection time of 38.3 milliseconds. |
| 01:40–01:49 | Show completed external example. External images are supported, but remain under manual review because their acquisition conditions are not validated. |
| 01:49–01:58 | Return to dashboard. This demonstrates real software inspection with simulated industrial automation, forming a foundation for future physical integration. Thank you. |

Use separate clips if required; preserve genuine results. Do not imply physical hardware has been assembled or tested. This document is the recording guide, not a verified transcript of the final video. The recorded demonstration and submission PPT are supplied separately through the competition submission materials.
