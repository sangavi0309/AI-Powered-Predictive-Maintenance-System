# Verification status

Checks completed while creating this archive:
- Python syntax compilation (maintenance, DAG and tests).
- Five data/feature unit tests passed: deterministic simulation/labels,
  independent machine splits, causal rolling features, invalid-input validation,
  and anomaly injection.
- All Grafana JSON and YAML/Compose YAML parsed successfully.
- CLI help and synthetic CSV generation checked.
- Local dashboard HTML generation and embedded JavaScript syntax checked
  using a small test fixture.

Not executed in the archive-creation environment:
- Full model training and end-to-end smoke test (PyTorch and XGBoost unavailable).
- Actual InfluxDB writes, Airflow execution and Grafana visualization
  (Docker/integration dependencies unavailable).

Run the README's installation commands and then
`python -m unittest discover -s tests -v` and `python -m maintenance run`.
The test suite includes a full model smoke test that automatically skips when
PyTorch/XGBoost are absent. No pretrained model or fabricated metrics are provided.
