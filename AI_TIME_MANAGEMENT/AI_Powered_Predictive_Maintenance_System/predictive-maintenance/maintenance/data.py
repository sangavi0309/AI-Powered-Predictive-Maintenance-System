"""Deterministic run-to-failure sensor simulation (NOT real equipment data)."""
import numpy as np
import pandas as pd
from .config import SENSORS, HORIZON, RUL_LIMIT, DEFAULT_MACHINES

def simulate_fleet(n_machines=DEFAULT_MACHINES, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for machine in range(1, n_machines + 1):
        life = int(rng.integers(125, 241))
        offsets = rng.normal(0, [2.0, .12, .15, 20.0])
        load_phase = rng.uniform(0, 2*np.pi)
        severity = rng.uniform(.85, 1.15)
        for cycle in range(1, life + 1):
            progress = cycle / life
            wear = severity * progress ** 2.5
            load = np.sin(cycle / 8.5 + load_phase)
            temp = 65 + 30*wear + 2*load + offsets[0] + rng.normal(0, .8)
            vib = 1.5 + 6*wear + .22*load + offsets[1] + rng.normal(0, .12)
            pressure = 8.5 - 2.6*wear + .10*load + offsets[2] + rng.normal(0, .09)
            rpm = 1550 - 260*wear + 23*load + offsets[3] + rng.normal(0, 12)
            rul = life - cycle
            rows.append((f"M-{machine:03d}", cycle, temp, vib, pressure, rpm,
                         min(rul, RUL_LIMIT), int(rul <= HORIZON)))
    return pd.DataFrame(rows, columns=["machine_id", "cycle", *SENSORS,
                                      "rul", "failure_soon"])

def split_machines(df, seed=42):
    """No machine can occur in more than one split."""
    ids = np.array(sorted(df.machine_id.unique()))
    if len(ids) < 10:
        raise ValueError("Use at least 10 machines for machine-level train/val/test splits.")
    np.random.default_rng(seed).shuffle(ids)
    a, b = int(.6*len(ids)), int(.8*len(ids))
    return tuple(df[df.machine_id.isin(part)].copy() for part in (ids[:a], ids[a:b], ids[b:]))

def validate_sensor_data(df):
    required = {"machine_id", "cycle", *SENSORS}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(df.columns))}")
    if df.empty or df[list(required)].isna().any().any():
        raise ValueError("Sensor data must be nonempty and cannot contain missing values.")
    df = df.copy()
    df["machine_id"] = df["machine_id"].astype(str)
    for c in ["cycle", *SENSORS]:
        df[c] = pd.to_numeric(df[c], errors="raise")
    if not np.isfinite(df[["cycle", *SENSORS]].to_numpy()).all():
        raise ValueError("Cycle/sensor values must be finite numbers.")
    if (df.cycle < 1).any() or (df.cycle % 1 != 0).any():
        raise ValueError("Cycle must be a positive integer.")
    if df.duplicated(["machine_id", "cycle"]).any():
        raise ValueError("Duplicate machine/cycle readings.")
    df["cycle"] = df["cycle"].astype(int)
    df = df.sort_values(["machine_id", "cycle"]).reset_index(drop=True)
    if (df.groupby("machine_id").cycle.diff().dropna() != 1).any():
        raise ValueError("Cycles must be consecutive for each machine.")
    return df

def inject_anomalies(df):
    """Introduce a vibration/temperature spike on selected demonstration machines."""
    df = df.copy()
    df["injected_anomaly"] = 0
    for machine in sorted(df.machine_id.unique())[:3]:
        idx = df[df.machine_id == machine].sort_values("cycle").index
        # Near the end, but not the failure cycle.
        i = idx[-9]
        df.loc[i, ["temperature", "vibration"]] += [12.0, 3.0]
        df.loc[i, "injected_anomaly"] = 1
    return df
