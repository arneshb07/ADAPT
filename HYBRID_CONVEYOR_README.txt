ADAPT — hybrid virtual inspection cell
Requires existing Phase 1, Phase 2, Phase 3 and Hybrid Inspection packages,
plus the previously downloaded accuracy experiment scripts and dataset.
Extract into the inner ADAPT project folder. No existing files are replaced.
Run: python -m pytest -q -p no:cacheprovider
Expected 43 tests if all previous phase tests installed.
Run: python -m streamlit run hybrid_conveyor_app.py
Fit/calibrate model, select dataset replay, all five categories, five images
per category, optional alignment off, initialize and start. Export session CSV.
External mode accepts up to 25 files, 20 MB per file and 100 MB total. The same
metal-nut type with a dark background is assumed. External files are held in
memory, not saved into training data. Every external item routes to REVIEW,
regardless of candidate screening signal. Invalid uploads prevent batch reset.
Virtual stop and injected camera/jam faults operate at event boundaries;
reset interlock then explicitly restart. Invalid dataset capture interlocks.
Reset batch after clearing fault if the source remains unavailable.
No hardware actuation, production acceptance, or physical safety claim.
FAIL is reserved. The virtual accept bin is development screening only.
Optional alignment is supplementary evidence and adds processing time.
Local: syntax check and 43 unit tests passed; no real dataset or Streamlit
runtime in development container. Live UI and real inference integration
must be verified on laptop. Original dashboards remain unchanged.
