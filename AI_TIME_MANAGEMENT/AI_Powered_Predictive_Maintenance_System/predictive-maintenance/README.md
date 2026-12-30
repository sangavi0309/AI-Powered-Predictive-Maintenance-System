# AI-Powered Predictive Maintenance System

A complete educational, locally runnable time-series / predictive analytics project.
Open the extracted folder in **Google Antigravity** (or any Python IDE). The project
uses Python, PyTorch LSTM, XGBoost, Apache Airflow, InfluxDB and Grafana. It creates
its own sensor data, so no dataset account or API key is required.

> **Important:** The default dataset is synthetic simulated machinery, not NASA C-MAPSS
> or real industrial records. The model's risk score is not a calibrated real-world
> failure probability. RUL means operating cycles (capped at 125), not days or hours.
> Alerts are demonstration recommendations only, not industrial safety decisions.
> Metrics are produced by training; no performance claims or pretrained weights are included.

## 1. Quick start in Antigravity (Windows)

1. Extract this ZIP, then open the extracted **predictive-maintenance** folder as
   your Antigravity workspace. Open its integrated terminal (PowerShell).
2. Install Python **3.11 or 3.12** if it isn't already installed. Install Docker Desktop
   only if using the Grafana/InfluxDB/Airflow components.
3. Run these commands in the workspace terminal:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m maintenance run
```

If you have multiple Python versions installed, `py -3.11 -m venv .venv` or `py -3.12 -m venv .venv` also works.
Using the virtual environment's python executable directly avoids PowerShell activation
policy errors. For a quick run, use `-m maintenance run --machines 20 --epochs 3`.

macOS/Linux equivalents:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Optional CPU-only PyTorch on Linux to avoid CUDA dependencies:
# python -m pip install "torch>=2.3,<3" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m maintenance run
```

The first run trains models on the 100-machine synthetic fleet (60 train / 20 validation / 20 independent test) and replays monitoring predictions for all 100 machines (`M-001` to `M-100`). CPU is sufficient;
dependency installation can take time and requires internet access. Do not interrupt
training. No Docker is necessary for this first demonstration.

4. Open `runtime/output/dashboard.html` in a browser. Select equipment and sensor,
   inspect observed vs next-cycle forecast, anomaly flags, risk, RUL, and alert status.
   It is an interactive static snapshot, not a live server.
5. Inspect `runtime/output/metrics.json` for genuine holdout performance.
6. To run again without retraining use `python -m maintenance demo` (on Windows,
   replace python with `.\.venv\Scripts\python.exe` in commands throughout).

## 2. Run full monitoring stack (Docker Desktop)

In PowerShell:

```powershell
Copy-Item .env.example .env
docker compose up -d influxdb grafana
```

On macOS/Linux use `cp .env.example .env`. Wait for InfluxDB to become healthy:
`docker compose ps`. Then publish the trained demo results:

```powershell
.\.venv\Scripts\python.exe -m maintenance demo --publish
```

| Tool | Address | Default login |
|---|---|---|
| Grafana | http://localhost:3000 | admin / local-demo-password |
| InfluxDB | http://localhost:8086 | maintenance / local-demo-password |
| Airflow (optional, see below) | http://localhost:8081 | admin / generated password |

In Grafana, open **Dashboards → Maintenance → Predictive Maintenance | Equipment Health**.
Select an equipment ID from the dropdown; use a last-six-hours time range. The dashboard
is provisioned with the Flux datasource and panels for all sensors, one-step forecast
(issued at current cycle's timestamp), anomaly scores/flags, RUL, risk and alerts.
The local HTML dashboard places forecasts at their target cycle instead.

The .env example supplies demo-only credentials. Change them for any nonlocal
deployment. Do not commit your .env file. The provided dashboard expects the default
InfluxDB bucket `equipment`; if you rename it, update the dashboard JSON's Flux queries.
InfluxDB initializes credentials only when its storage is new.

### Airflow automation

Start the optional local orchestration container:

```powershell
docker compose --profile orchestration up -d --build
docker compose logs airflow
```

Airflow uses standalone local mode (SQLite / SequentialExecutor) for this lab,
mapped by default to host port `8081` (override with `AIRFLOW_PORT` in `.env` if needed).
It generates an admin password; check the logs or run:

```powershell
docker compose exec -T airflow cat /opt/airflow/standalone_admin_password.txt
```

At http://localhost:8081 find the `predictive_maintenance` DAG. Unpause it to run
hourly or trigger it manually (or via CLI: `docker compose exec -T airflow airflow dags trigger predictive_maintenance`).
The DAG fits models on its first execution, then
publishes a simulated replay to InfluxDB. The Airflow container has its own runtime
volume, separate from the host's runtime folder; its first training is independent.
The DAG replays the same deterministic holdout data with recent timestamps each run;
it does not collect live IoT signals.

Stop containers: `docker compose --profile orchestration down`.
Add `-v` **only if you intend to delete all Docker-stored data and credentials**.

## 3. Model design

```
Synthetic sensor history (temperature, vibration, pressure, rpm)
                  |
         Validate / sort by machine + cycle
                  |
       Split train / validation / test by machine
            ______|__________________________
           |                                 |
  Causal rolling features           StandardScaler (train only)
           |                                 |
  XGBoost classifier & regressor    PyTorch LSTM (16-cycle history)
           |                                 |
  Failure risk in next 20 cycles   Next-cycle multivariate forecast
  Remaining useful life             Anomaly = residual > val 99th percentile
            \___________________________/
                         |
             Health score + alert severity
                         |
             CSV / local HTML / InfluxDB
                                    |
                            Grafana dashboard
                                    ^
                   Airflow schedules replay
```

- **Sensor processing:** validation, chronological sorting and per-machine rolling
  statistics over the current and previous readings. Consecutive cycles are required;
  invalid/missing readings produce a clear error rather than silently inventing data.
- **Failure classification:** XGBoost binary classifier, positive if actual RUL <= 20
  cycles. Output is a model score on a 0–1 scale, not calibrated.
- **Remaining useful life:** separate XGBoost regressor on the same causal features;
  target and output are bounded to 0–125 cycles.
- **Forecasting:** LSTM consumes the previous 16 sensor vectors and predicts the next
  multivariate observation. StandardScaler uses training data only.
- **Anomaly detection:** compare the LSTM forecast for the observed cycle against its
  actual normalized readings. RMSE above the 99th percentile of clean validation
  residuals flags an anomaly. Demonstration replay injects spikes in three machines.
- **Alerts:** high/elevated failure score, very low/low RUL, or anomaly flags.
  Critical for score >= 0.75 or RUL <= 10; Warning for score >= 0.5, RUL <= 25,
  or anomaly if not critical; otherwise Healthy. Health score is a simple heuristic.
- **Evaluation:** split by machine (60/20/20) before fitting. Classifier accuracy,
  precision, recall, F1, ROC-AUC, average precision and confusion matrix; RUL MAE/RMSE;
  next-step MAE per sensor in original units; clean-holdout anomaly flag rate. Metrics
  measure performance only on synthetic data; validation residuals do not establish
  real-world anomaly detection accuracy.

## 4. Input data format

A ready-to-inspect example is in `data/sample_synthetic_fleet.csv`. The training
command generates a larger reproducible fleet automatically.

| Column | Meaning |
|---|---|
| machine_id | Unique equipment identifier, e.g. M-001 |
| cycle | Positive, consecutive operating cycle per machine |
| temperature | °C |
| vibration | mm/s |
| pressure | bar |
| rpm | Revolutions per minute |
| rul | Capped remaining cycles (training label; optional for inference) |
| failure_soon | 1 if RUL <=20, else 0 (training label; optional for inference) |

Run inference on a compatible CSV after training:

```bash
python -m maintenance predict --input data/sample_synthetic_fleet.csv
# add --publish to write to InfluxDB
```

Provide at least 17 consecutive readings per machine to compute residuals. Forecast
and risk outputs are not validated on real machines and will not automatically adapt
to other sensor units/ranges. The provided sample overlaps the synthetic training
generator's seed, so use the holdout demo for evaluation instead of this sample.

## 5. Files and commands

```text
predictive-maintenance/
  maintenance/                 Python package
    data.py                     Sensor generation and validation
    features.py                 Causal rolling feature extraction
    lstm.py                     PyTorch LSTM sequences and training
    train.py                    XGBoost and LSTM training/evaluation
    predict.py                  Detection, scoring, and alert rules
    influx.py                   InfluxDB publishing
    report.py                   Offline dashboard generation
    cli.py                      Commands
  data/sample_synthetic_fleet.csv
  dags/predictive_maintenance.py
  grafana/                      Dashboard JSON + auto-provisioning
  tests/                        Unit and model smoke tests
  Dockerfile.airflow
  docker-compose.yml
  requirements.txt
  .env.example
  ANTIGRAVITY_PROMPT.md
  DEMO_GUIDE.md
  PROJECT_REPORT.md
  README.md
```

Additional documentation:
- `PROJECT_REPORT.md`: Objective, architecture, dataset, algorithms, evaluation results, and limitations
- `DEMO_GUIDE.md`: Step-by-step live demonstration guide for local ML, Grafana, and Airflow

| Command | Result |
|---|---|
| python -m maintenance generate | Generate standalone synthetic CSV |
| python -m maintenance train | Train + evaluate all models |
| python -m maintenance demo | Replay all 100 machines, predictions and alerts |
| python -m maintenance run | Train and demo in one command |
| python -m maintenance demo --publish | Replay and publish to InfluxDB |
| python -m unittest discover -s tests -v | Run tests |

Generated files are under `runtime/`:
- `models/`: two XGBoost JSON artifacts, LSTM .pt weights, scaler, metadata
- `data/`: full generated training fleet and held-out fleet
- `output/metrics.json`: evaluation results
- `output/predictions.csv`: all scored observations
- `output/latest_status.csv`: latest status per equipment
- `output/alerts.csv`: warning/critical records
- `output/dashboard.html`: self-contained interactive dashboard

### Troubleshooting

- Python not found: install Python 3.11/3.12 and use the correct launcher.
- Module not found: install requirements into the same virtual environment used to run commands.
- InfluxDB connection refused: start Docker and wait for its healthcheck before publishing.
- InfluxDB unauthorized: ensure .env token matches the initialized InfluxDB token.
- Grafana empty: run `demo --publish`, use last six hours, select a machine, and check datasource configuration.
- Airflow build takes time: PyTorch and XGBoost packages are large; ensure disk space and internet.
- Port occupied: change the host-side port in Compose and adjust any local URLs accordingly.

## 6. Possible extension

Replace the synthetic generator with a correctly licensed real run-to-failure dataset
(e.g. NASA C-MAPSS after mapping its sensor channels and labels), evaluate on
independent machines, calibrate risks, tune thresholds and integrate real sensor streams.
Use a production database, distributed executor, secure credentials, and proper alert
notification channels for deployment; these are not part of this educational demo.
