# Reproduction and version notes

This snapshot combines the original Stage 2 source export and six sequential Stage 3 ZIP upgrades, plus seven standalone accuracy experiments. Original Python files were reconstructed from named export sections; no inspection algorithms were changed during packaging. The root README, dependency manifest and ignore rules were refreshed. Previous per-upgrade README files remain at the root for provenance.

- `app.py`: original dashboard with inspection history and EWMA-style trend.
- `simulation_app.py`, `simulation_app_phase2.py`, `simulation_app_phase3.py`: successive virtual-cell, conveyor and interlock demos.
- `hybrid_inspection.py`, `hybrid_app.py`: consolidated engine and benchmark / standalone dashboard.
- `hybrid_conveyor_app.py`: integrated hybrid conveyor.
- `hybrid_conveyor_demo.py`: final dashboard with hardware-architecture view.

The previously observed Windows OneDrive `OSError: [Errno 9] Bad file descriptor` affected CSV/cache writing, not necessarily inference. Use `python -m pytest -q -p no:cacheprovider`. For the original evaluator, if `OUTPUT` is defined as in the exported source, use:

```powershell
python -c "import os; from pathlib import Path; import evaluate_anomaly as e; e.OUTPUT = Path(os.environ['TEMP']) / 'anomaly_scores.csv'; e.main()"
```

The supplied terminal capture shows 31 passed before the two additional upgrade test groups were installed. A reconstructed suite previously reported 43 tests, not a confirmed final laptop test count. See the packaging check in `evidence/PACKAGING_CHECK.md` for this snapshot. Actual model execution requires the external dataset and compatible pretrained weights; Streamlit visual integration must be checked on the target laptop. No Pi or physical cycle benchmark is provided.
