# Demonstration Guide: AI-Powered Predictive Maintenance System

This guide walks through demonstrating both the **local ML pipeline** and the **full Docker monitoring & orchestration stack** (InfluxDB, Grafana, and Apache Airflow).

---

## 1. Prerequisites & Environment Check
Open a PowerShell terminal in the project root (`predictive-maintenance`):

```powershell
cd C:\AI_TIME_MANAGEMENT\AI_Powered_Predictive_Maintenance_System\predictive-maintenance
```

If `.venv` is not already set up:
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Verify all 6 unit and end-to-end smoke tests pass:
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## 2. Part A — Local ML Training, Prediction & Offline Dashboard
1. **Run training + holdout replay in one step** (or run `demo` alone if models are already trained):
   ```powershell
   .\.venv\Scripts\python.exe -m maintenance run
   # Or, to replay without retraining:
   .\.venv\Scripts\python.exe -m maintenance demo
   ```
2. **Show evaluation metrics:** Open `runtime/output/metrics.json` to display:
   - XGBoost failure classification (`accuracy`, `precision`, `recall`, `f1`, `roc_auc`, `confusion_matrix`)
   - XGBoost RUL regression (`mae_cycles`, `rmse_cycles`)
   - PyTorch LSTM next-cycle sensor MAE (`temperature`, `vibration`, `pressure`, `rpm`) and validation MSE progression
   - Anomaly detection threshold (`validation_residual_p99`) and clean holdout flag rate
3. **Show generated prediction & alert CSVs:**
   - `runtime/output/latest_status.csv` — latest snapshot per machine (`100` machines: `M-001`–`M-100`)
   - `runtime/output/alerts.csv` — all `Warning` and `Critical` cycles
   - `runtime/output/predictions.csv` — full scored cycle history (`14,449` rows across all `100` machines)
4. **Open the offline interactive HTML dashboard:**
   ```powershell
   Start-Process ".\runtime\output\dashboard.html"
   ```
   In the browser:
   - Point out the top summary cards (**Machines**, **Healthy**, **Warning**, **Critical**, **Anomaly events**).
   - Select **`M-001`** (Healthy) and view **Temperature** or **Vibration** to show the one-cycle LSTM forecast dashed line tracking observed values and the red anomaly spike dot at **cycle 67** (`injected_anomaly`).
   - Switch to **`M-003`** or **`M-013`** (Critical) and inspect **Failure likelihood score (%)**, **Estimated RUL (cycles)**, and **Anomaly residual** against the threshold line.
   - Filter the bottom table by **Healthy / Warning / Critical** and demonstrate **Export latest CSV**.

---

## 3. Part B — InfluxDB & Grafana Live Monitoring
1. **Ensure `.env` exists and start InfluxDB + Grafana:**
   ```powershell
   if (-not (Test-Path .env)) { Copy-Item .env.example .env }
   docker compose up -d --wait influxdb grafana
   docker compose ps
   ```
2. **Publish ML predictions to InfluxDB:**
   ```powershell
   .\.venv\Scripts\python.exe -m maintenance demo --publish
   ```
   Confirm output ends with: `Published 14449 points to equipment.`
3. **Open Grafana:**
   - URL: `http://localhost:3000`
   - Login: `admin` / `local-demo-password`
   - Navigate to **Dashboards → Maintenance → Predictive Maintenance | Equipment Health** (direct URL: `http://localhost:3000/d/predictive-maintenance/predictive-maintenance-equipment-health?orgId=1&from=now-6h&to=now`).
   - Set the time picker to **Last 6 hours**.
4. **Demonstrate equipment states in Grafana:**
   - **Healthy machine (`M-001`, `M-091`, etc.):**
     - `Health score / 100` displays **green** (`80–100`), `Failure risk score` is green (`< 1%`), `Alert severity` is `0` (green), and `Latest maintenance recommendation` shows `No alert`.
     - On `M-001`, inspect **Anomaly residual vs threshold** and **Anomaly flags** to point out the injected anomaly spike (`score > threshold`).
   - **Warning machine (`M-059`, etc.):**
     - `Alert severity` is `1` (orange) and `Latest maintenance recommendation` shows `Elevated failure risk; Schedule maintenance`.
   - **Critical machines (`M-003`, `M-013`, `M-100`, etc.):**
     - `Health score / 100` displays **red** (`< 50`), `Failure risk score` is red (`> 90%`), `Estimated remaining life` is low, `Alert severity` is `2` (red), and `Latest maintenance recommendation` displays `High failure risk; Very low estimated RUL` (or `Schedule maintenance`).
   - **Sensor & Forecast panels:** Show observed vs `next_*` one-step-ahead LSTM forecasts across Temperature, Vibration, Pressure, and RPM.

---

## 4. Part C — Apache Airflow Orchestration
1. **Build and start the Airflow container:**
   ```powershell
   docker compose --profile orchestration up -d --build
   docker compose --profile orchestration ps
   ```
   *(Default host port is `8081` in `docker-compose.yml` to avoid colliding with common services on `8080`.)*
2. **Retrieve the generated Airflow standalone admin password:**
   ```powershell
   docker compose exec -T airflow cat /opt/airflow/standalone_admin_password.txt
   ```
3. **Open the Airflow Web UI:**
   - URL: `http://localhost:8081`
   - Username: `admin`
   - Password: the value printed above
4. **Demonstrate the `predictive_maintenance` DAG:**
   - Locate `predictive_maintenance` on the DAGs page (or directly at `http://localhost:8081/dags/predictive_maintenance/grid`).
   - Unpause the DAG toggle (if paused) and click **Trigger DAG** (play icon).
   - Alternatively, trigger and inspect from CLI:
     ```powershell
     docker compose exec -T airflow airflow dags unpause predictive_maintenance
     docker compose exec -T airflow airflow dags trigger predictive_maintenance
     docker compose exec -T airflow airflow dags list-runs -d predictive_maintenance
     ```
   - Open **Grid** view to show both tasks green (`success`):
     1. `fit_if_needed` — checks/trains models in `/opt/maintenance/runtime`
     2. `replay_and_publish` — runs `demo(publish=True)` and writes `14,449` fresh points across all `100` machines (`M-001`–`M-100`) to InfluxDB
5. **Refresh Grafana (`http://localhost:3000`)** to verify updated timestamps from the Airflow-triggered replay.

---

## 5. Stopping Services After the Demo
- Stop all containers while preserving volumes/data:
  ```powershell
  docker compose --profile orchestration down
  ```
- Stop and delete all Docker-stored volumes (reset InfluxDB/Grafana/Airflow state):
  ```powershell
  docker compose --profile orchestration down -v
  ```
