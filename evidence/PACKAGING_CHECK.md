# Repository packaging verification

The reconstructed source was checked in the packaging environment:

```text
python -m compileall -q .
# completed without errors
python -m pytest -q -p no:cacheprovider
........................................... [100%]
43 passed in 2.59s
```

CSV verification: anomaly baseline 115 rows, ROC-AUC 0.8577712609970675 and AP 0.9670782184909343. Hybrid conveyor export 25 rows, 9 PASS and 16 REVIEW, mean inspection-processing time 53.10 ms, median 52.87 ms. These checks reproduce saved evidence, not new dataset inference. The environment has no MVTec images or live Streamlit runtime; fresh model fit, real inference and physical hardware testing were not performed during packaging. Unit tests are not equivalent to an independently validated defect screening benchmark.
