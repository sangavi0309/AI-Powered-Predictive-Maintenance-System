"""Fit XGBoost classifiers/regressors and PyTorch LSTM, evaluate holdout machines."""
import json
import joblib
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, mean_absolute_error,
                             mean_squared_error, confusion_matrix)
from xgboost import XGBClassifier, XGBRegressor
from .config import *
from .data import simulate_fleet, split_machines
from .features import FEATURE_NAMES, feature_frame
from .lstm import fit_lstm, sequences, forecast, residual_scores

def train_models(machines=DEFAULT_MACHINES, epochs=8, seed=SEED):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    ensure_dirs()
    fleet = simulate_fleet(machines, seed)
    train, val, test = split_machines(fleet, seed)
    fleet.to_csv(DATA_DIR / "training_fleet.csv", index=False)
    test.to_csv(DATA_DIR / "holdout_fleet.csv", index=False)
    tr, te = feature_frame(train), feature_frame(test)
    x, xt = tr[FEATURE_NAMES], te[FEATURE_NAMES]
    y, yt = tr.failure_soon, te.failure_soon
    clf = XGBClassifier(n_estimators=140, max_depth=4, learning_rate=.075,
                        subsample=.9, colsample_bytree=.9, n_jobs=2, random_state=seed,
                        scale_pos_weight=float((y == 0).sum() / (y == 1).sum()),
                        eval_metric="logloss")
    reg = XGBRegressor(n_estimators=180, max_depth=4, learning_rate=.075,
                       subsample=.9, colsample_bytree=.9, n_jobs=2,
                       random_state=seed, objective="reg:squarederror")
    clf.fit(x, y)
    reg.fit(x, tr.rul)
    prob = clf.predict_proba(xt)[:, 1]
    cls = (prob >= .5).astype(int)
    rul = np.clip(reg.predict(xt), 0, RUL_LIMIT)
    scaler = StandardScaler().fit(train[SENSORS])
    lstm, history = fit_lstm(train, val, scaler, epochs, seed)
    vx, vy, _ = sequences(val, scaler)
    threshold = float(np.quantile(residual_scores(lstm, vx, vy), .99))
    tx, ty, _ = sequences(test, scaler)
    predicted = scaler.inverse_transform(forecast(lstm, tx))
    actual = scaler.inverse_transform(ty)
    metrics = {
        "data_source": "Synthetic run-to-failure sensor simulation",
        "total_machines": machines,
        "train_machines": sorted(train.machine_id.unique().tolist()),
        "validation_machines": sorted(val.machine_id.unique().tolist()),
        "test_machines": sorted(test.machine_id.unique().tolist()),
        "failure_horizon_cycles": HORIZON,
        "rul_cap_cycles": RUL_LIMIT,
        "classification": {"accuracy": float(accuracy_score(yt, cls)),
                           "precision": float(precision_score(yt, cls, zero_division=0)),
                           "recall": float(recall_score(yt, cls, zero_division=0)),
                           "f1": float(f1_score(yt, cls, zero_division=0)),
                           "roc_auc": float(roc_auc_score(yt, prob)),
                           "average_precision": float(average_precision_score(yt, prob)),
                           "confusion_matrix": confusion_matrix(yt, cls).tolist()},
        "rul": {"mae_cycles": float(mean_absolute_error(te.rul, rul)),
                "rmse_cycles": float(np.sqrt(mean_squared_error(te.rul, rul)))},
        "next_cycle_forecast_mae": {s: float(v) for s,v in zip(SENSORS, np.mean(abs(predicted-actual), axis=0))},
        "anomaly": {"validation_residual_p99": threshold,
                    "clean_holdout_flag_rate": float(np.mean(residual_scores(lstm, tx, ty)>threshold))},
        "lstm_training_history": history,
    }
    clf.save_model(MODEL_DIR / "failure_classifier.json")
    reg.save_model(MODEL_DIR / "rul_regressor.json")
    joblib.dump(scaler, MODEL_DIR / "sensor_scaler.joblib")
    torch.save(lstm.state_dict(), MODEL_DIR / "lstm.pt")
    (MODEL_DIR / "metadata.json").write_text(json.dumps({"features": FEATURE_NAMES,
        "sensors": SENSORS, "window": WINDOW, "anomaly_threshold":threshold, "seed":seed,
        "machines": machines}, indent=2))
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    return metrics
