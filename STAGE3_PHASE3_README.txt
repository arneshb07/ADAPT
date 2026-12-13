ADAPT Stage 3 - Phase 3: Virtual interlocks

Requires installed Phase 1 and Phase 2 files. Extract this archive into the
inner ADAPT directory (the folder containing app.py). No old files replaced.
Use the already activated project Python environment.

python -m pytest -q -p no:cacheprovider
python -m streamlit run simulation_app_phase3.py

Test: select good and scratch, 2 images per category, event interval 2 seconds.
Initialize batch. Start automatic replay. Press Virtual stop or Inject conveyor
jam before completion. Confirm controller shows INTERLOCKED, progression ceases
and routed count stops increasing after the current event finishes. Reset
interlock; confirm paused. Explicitly start/resume or advance one event.
For a deterministic camera fault test, initialize a new batch, click Arm camera
fault BEFORE starting, then start. It stops at TRIGGERED before image capture.
Reset interlock, then start again. The same part is retried. No record is added
until inspection and routing complete. If a real file is unreadable, it trips
again until the file is available or a new batch is initialized after reset.

Stop/jam are injected software events, not physical sensor detection. Interlock
is processed at an event boundary; cannot interrupt in-progress model inference
or browser animation. Diagram freezes at the logical event endpoint. Reset is
not automatic restart. No physical E-stop, actuator, safety certification,
validated FAIL rule or physical performance is claimed.

Local verification: 30 tests passed using reconstructed source and original
Phase 1/2 archives. Six new tests use synthetic images and stub inference;
Python syntax compilation passed. Streamlit is not installed in the test
container, and MVTec images are not included, so live UI and model integration
need to be tested on the user's machine. Preserve screenshots and export CSV.
