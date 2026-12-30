"""Causal rolling features for XGBoost; no future or target column inputs."""
from .config import SENSORS
from .data import validate_sensor_data

FEATURE_NAMES = ["cycle", *SENSORS] + [
    f"{s}_{stat}" for s in SENSORS for stat in ("mean5", "std5", "delta5", "mean15")
]

def feature_frame(df):
    df = validate_sensor_data(df)
    for s in SENSORS:
        g = df.groupby("machine_id", sort=False)[s]
        df[f"{s}_mean5"] = g.transform(lambda v: v.rolling(5, min_periods=1).mean())
        df[f"{s}_std5"] = g.transform(lambda v: v.rolling(5, min_periods=1).std(ddof=0))
        df[f"{s}_delta5"] = df[s] - g.shift(5).fillna(df[s])
        df[f"{s}_mean15"] = g.transform(lambda v: v.rolling(15, min_periods=1).mean())
    return df
