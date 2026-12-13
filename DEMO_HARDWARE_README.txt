ADAPT | Final video dashboard upgrade

Extract the ZIP contents into the same inner ADAPT folder as hybrid_conveyor_app.py.
Existing hybrid conveyor and its dependencies must already be installed.
Run: python -m streamlit run hybrid_conveyor_demo.py

Select Hardware architecture at the top to show the 1080p diagram; choose Live inspection to use the existing dashboard. Opening architecture pauses a running replay at an event boundary. Return and explicitly resume. For recording, switch before starting a batch or after completion. A fresh Streamlit process may require model fitting again.

No existing files are overwritten. All previous inspection, calibration and controller code is unchanged. No GPIO or camera code is introduced. The diagram is a system-level proposal, not a build-ready pinout or evidence of assembly. Camera model, drivers, sensor, actuator, supplies and safety design require verification. The diagram can be downloaded as PNG in the architecture view.

Checked: Python syntax; original app source preserved except for inserted presentation view; rendered PNG. Full Streamlit execution not tested in this environment.
