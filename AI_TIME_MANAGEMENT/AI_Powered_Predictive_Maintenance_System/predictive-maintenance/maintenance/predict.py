"""Inference and rule-based alerting using only observed cycles."""
import json
import joblib
import numpy as np
import pandas as pd
import torch
from xgboost import XGBClassifier, XGBRegressor
from .config import *
from .features import feature_frame, FEATURE_NAMES
from .lstm import SensorLSTM, sequences, latest_windows, forecast, residual_scores

def alert_for(prob, rul, anomaly):
    # Demonstration thresholds: not an industrial safety or shutdown controller.
    reasons = []
    if prob >= .75: reasons.append("High failure risk")
    elif prob >= .5: reasons.append("Elevated failure risk")
    if rul <= 10: reasons.append("Very low estimated RUL")
    elif rul <= 25: reasons.append("Schedule maintenance")
    if anomaly: reasons.append("Unusual sensor readings")
    level = 2 if prob >= .75 or rul <= 10 else 1 if reasons else 0
    return ["Healthy", "Warning", "Critical"][level], level, "; ".join(reasons) or "No alert"

def predict_frame(df):
    ensure_dirs()
    meta = json.loads((MODEL_DIR / "metadata.json").read_text())
    if meta["features"] != FEATURE_NAMES or meta["sensors"] != SENSORS or meta["window"] != WINDOW:
        raise ValueError("Model metadata is incompatible; retrain.")
    threshold = meta["anomaly_threshold"]
    clf, reg = XGBClassifier(n_jobs=2), XGBRegressor(n_jobs=2)
    clf.load_model(MODEL_DIR / "failure_classifier.json")
    reg.load_model(MODEL_DIR / "rul_regressor.json")
    scaler = joblib.load(MODEL_DIR / "sensor_scaler.joblib")
    model = SensorLSTM()
    model.load_state_dict(torch.load(MODEL_DIR / "lstm.pt", map_location="cpu", weights_only=True))
    torch.set_num_threads(2)
    df = feature_frame(df)
    short = df.groupby("machine_id").size()
    short = short[short <= WINDOW]
    if not short.empty:
        raise ValueError(f"Need at least {WINDOW+1} readings for each machine: {short.index.tolist()}")
    x, y, keys = sequences(df, scaler)
    scores = residual_scores(model, x, y)
    result = df.set_index(["machine_id","cycle"]).loc[keys].reset_index()
    result["anomaly_score"] = scores
    result["anomaly"] = (scores > threshold).astype(int)
    result["anomaly_threshold"] = threshold
    result["failure_probability"] = clf.predict_proba(result[FEATURE_NAMES])[:,1]
    result["predicted_rul"] = np.clip(reg.predict(result[FEATURE_NAMES]), 0, RUL_LIMIT)
    fx, fkeys = latest_windows(df, scaler)
    fc = pd.DataFrame(scaler.inverse_transform(forecast(model, fx)),
                      columns=[f"next_{s}" for s in SENSORS])
    fc[["machine_id","cycle"]] = pd.DataFrame(fkeys, columns=["machine_id","cycle"])
    result = result.merge(fc, on=["machine_id","cycle"], validate="one_to_one")
    result[["status", "severity", "alert"]] = pd.DataFrame(
        [alert_for(p,r,a) for p,r,a in zip(result.failure_probability, result.predicted_rul, result.anomaly)],
        index=result.index)
    result["health_score"] = np.clip((1-result.failure_probability)*100 - 15*result.anomaly, 0, 100)
    cols = ["machine_id","cycle",*SENSORS,*[f"next_{s}" for s in SENSORS],
            "failure_probability","predicted_rul","anomaly_score","anomaly_threshold","anomaly",
            "status","severity","alert","health_score"]
    return result[cols + [c for c in ["rul","failure_soon","injected_anomaly"] if c in result]]

def timestamp_replay(df):
    """Map simulated cycles to a recent one-minute timeline for visualization."""
    df = df.copy()
    age = df.groupby("machine_id").cycle.transform("max") - df.cycle
    df["timestamp"] = pd.Timestamp.now(tz="UTC").floor("s") - pd.to_timedelta(age, unit="min")
    return df
