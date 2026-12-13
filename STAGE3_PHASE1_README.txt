ADAPT Stage 3 - Phase 1 (software-in-the-loop, manual stepping)

Extract this ZIP into the inner ADAPT folder containing app.py.
Only these NEW files are included:
  simulation_app.py
  src/inspection_pipeline.py
  simulation/virtual_cell.py
  tests/test_virtual_cell.py
  STAGE3_PHASE1_README.txt
Keep the existing files and __init__.py files unchanged.

In the active VS Code PowerShell terminal at the inner ADAPT folder:
  python -m pytest -q
  python -m streamlit run simulation_app.py

Uses existing dependencies, pretrained model and local MVTec data. No extra packages expected if the original application worked. Select reference, categories and images per category, initialize batch, then follow the event button in order. The anomaly bank initializes on the first inspection. The decision uses model outputs, not category names. Settings are frozen at initialization. Export session results before resetting.

Verification here: 14 original tests + 6 new tests passed using source reconstructed from your uploaded export; new tests use fake model scores and synthetic images, not measured anomaly performance. Streamlit GUI and real pretrained model/dataset inference have not been executed here. No physical hardware is operated. No FAIL constraint, continuous animation, emergency stop, or physical validation in Phase 1. Simulation session CSV is separate from the original inspection log. The original app.py is unchanged and retains its previous decision behavior.
