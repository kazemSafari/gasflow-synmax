# Anomaly Detection (📉)

- Purpose: Detect anomalies on preprocessed canonical data; optional linking to news.
- Entrypoints: `detect_anomalies.py`, `pipeline_rolling_zscore.py`, `anomaly_detection_suite.py`
- In/Out:
  - In: canonical parquet/df from `preprocessing/`
  - Out: anomaly tables, plots, and ids for downstream linking
- Tree:
  - `detect_anomalies.py` – core detection runners
  - `pipeline_rolling_zscore.py` – rolling z-score pipeline (writes to `results/anomaly_detection/pipeline_rolling_zscore/`)
  - `anomaly_detection_suite.py` – multi-method wrappers
  - `anomaly_news_linker.py` – optional anomaly-to-news linking
