ADAPT Stage 3 - Phase 2: animated virtual inspection cell

Prerequisite: Phase 1 installed and working. Extract these five NEW files into
C:\Users\LENOVO\OneDrive\Documents\ADAPT\ADAPT (same directory as app.py).
No existing files are replaced. Keep Phase 1 as a fallback.

1. Stop the existing Streamlit server with Ctrl+C.
2. In the activated virtual environment, run:
   python -m pytest -q -p no:cacheprovider
   Expected if all previous and new files are present: 24 passed.
3. Run:
   python -m streamlit run simulation_app_phase2.py
4. Choose a known-good reference, good and scratch categories, 1 image per
   category, default thresholds and event interval 0.8 s. Initialize the batch.
5. Click Start / resume automatic replay. Watch the station animation, actual
   inspection, virtual routing, counters and event log. Pause after current
   event and resume if desired. Advance one event is the manual fallback.
6. At COMPLETE, export the session CSV and capture screenshots.

Phase 2 uses actual Phase 1 image inspection and decisions. Input category
selects a dataset image but does not determine its decision. Routing is virtual;
no validated FAIL rule is enabled. A good-labelled image may produce REVIEW.
Timing excludes model initialization, acquisition, animation and routing.
The virtual event interval is a visualization pacing setting, not physical
conveyor speed. Pause acts between events and is not a hardware emergency stop.
The last inspected images and results are retained at batch completion.

Validation: 24 tests passed locally against the reconstructed source; the
new tests use synthetic images and stub model scores. New Python files compile.
Standalone SVG preview was rendered in Chromium. Streamlit and the MVTec
dataset were not available locally, so full live dashboard and real inference
must be verified on the user's computer. No physical testing is claimed.
