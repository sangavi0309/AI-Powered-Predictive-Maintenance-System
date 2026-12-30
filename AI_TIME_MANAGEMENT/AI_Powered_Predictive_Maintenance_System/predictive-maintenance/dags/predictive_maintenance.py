"""Hourly synthetic replay using Airflow 2.10. Manual trigger also supported."""
from datetime import timedelta
import pendulum
from airflow.decorators import dag, task

@dag(dag_id="predictive_maintenance", schedule="@hourly",
     start_date=pendulum.datetime(2025, 1, 1, tz="UTC"), catchup=False,
     max_active_runs=1, default_args={"retries": 1, "retry_delay": timedelta(minutes=2)},
     tags=["ml", "maintenance", "simulation"])
def maintenance_dag():
    @task
    def fit_if_needed():
        import json
        from maintenance.config import MODEL_DIR, DATA_DIR, DEFAULT_MACHINES
        files = [MODEL_DIR / name for name in ("metadata.json","failure_classifier.json",
                "rul_regressor.json","sensor_scaler.joblib","lstm.pt")]
        fleet_files = [DATA_DIR / "training_fleet.csv", DATA_DIR / "holdout_fleet.csv"]
        meta_ok = False
        meta_path = MODEL_DIR / "metadata.json"
        if meta_path.exists():
            meta_ok = json.loads(meta_path.read_text()).get("machines") == DEFAULT_MACHINES
        if not (all(p.exists() for p in files + fleet_files) and meta_ok):
            from maintenance.train import train_models
            train_models(machines=DEFAULT_MACHINES)
        return "models ready"

    @task
    def replay_and_publish(_ready):
        from maintenance.cli import demo
        result = demo(publish=True)
        return {"rows": len(result), "alerts": int((result.severity > 0).sum())}

    replay_and_publish(fit_if_needed())

pipeline = maintenance_dag()
