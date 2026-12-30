"""Write raw readings and prediction results to InfluxDB 2.x."""
import os
from dotenv import load_dotenv
from .config import ROOT, SENSORS

def write_predictions(df):
    from influxdb_client import InfluxDBClient, Point, WritePrecision
    from influxdb_client.client.write_api import SYNCHRONOUS
    load_dotenv(ROOT / ".env")
    url = os.getenv("INFLUX_URL", "http://localhost:8086")
    token = os.getenv("INFLUX_TOKEN")
    org = os.getenv("INFLUX_ORG", "maintenance-lab")
    bucket = os.getenv("INFLUX_BUCKET", "equipment")
    if not token:
        raise ValueError("Set INFLUX_TOKEN in .env before using --publish.")
    floats = [*SENSORS, *[f"next_{s}" for s in SENSORS], "failure_probability",
              "predicted_rul", "anomaly_score", "anomaly_threshold", "health_score"]
    points = []
    for row in df.itertuples(index=False):
        p = Point("equipment_health").tag("machine_id", row.machine_id)
        for col in floats:
            p.field(col, float(getattr(row,col)))
        for col in ["cycle", "anomaly", "severity"]:
            p.field(col, int(getattr(row,col)))
        p.field("status", row.status).field("alert", row.alert)
        p.time(row.timestamp.to_pydatetime(), WritePrecision.S)
        points.append(p)
    with InfluxDBClient(url=url, token=token, org=org, timeout=30000) as client:
        with client.write_api(write_options=SYNCHRONOUS) as api:
            for i in range(0,len(points),1000):
                api.write(bucket=bucket, org=org, record=points[i:i+1000])
    print(f"Published {len(points)} points to {bucket}.")
