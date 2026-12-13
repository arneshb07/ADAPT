ADAPT — consolidated development inspection (A8)
Extract into the inner ADAPT directory. Only new files are included.
Requires all previously supplied accuracy_*.py scripts and existing src modules.
Use existing activated Python virtual environment.

1. python -m pytest -q -p no:cacheprovider
2. python hybrid_inspection.py
   Reports: %TEMP%\ADAPT_hybrid_benchmark\<timestamp>\hybrid_results.csv and hybrid_summary.json
3. python -m streamlit run hybrid_app.py
   Fit/calibrate model; select dataset or external upload; Inspect component.

Uses the same deterministic normal split, 4,000 foreground patch bank, repaired
foreground mask, multi-layer ResNet18, geometry and LAB colour measurements.
Branch and joint limits are freshly calibrated on held-out normals. No test labels
are used for thresholds or inspection. No cached evaluation scores used.
Optional silhouette-initialized alignment and surface score are diagnostics only.
Anomaly candidates are fixed-threshold overlays, not confirmed physical defects.
Missing required measurements lead to REVIEW. External images always require
manual review even if experimental signal is PASS. FAIL is not enabled. The
benchmark's PASS is a development-only screening decision, not release approval.
The expected development comparison from cached scores is 12/93 defects missed,
7/22 normals flagged. The live benchmark must reproduce or revise these counts.
No physical safety, external validity, independent test or production claim.
Local test suite: 37 passed in reconstructed source; 159/159 decision parity;
synthetic mock detector fit/calibration/inspection passed. Live Streamlit and
pretrained inference on real dataset have not been run in the packaging environment.
