"""Command line entry point: python -m maintenance ..."""
import argparse
from pathlib import Path
import pandas as pd
from .config import DATA_DIR, OUTPUT_DIR, MODEL_DIR, ensure_dirs, SEED, DEFAULT_MACHINES
from .data import simulate_fleet, inject_anomalies, validate_sensor_data

def generate(machines=DEFAULT_MACHINES, seed=SEED):
    ensure_dirs()
    path = DATA_DIR / "synthetic_fleet.csv"
    simulate_fleet(machines, seed).to_csv(path, index=False)
    print(f"Generated {path}")
    return path

def persist_predictions(df, publish=False):
    from .predict import predict_frame, timestamp_replay
    from .report import write_dashboard
    result = timestamp_replay(predict_frame(df))
    result.to_csv(OUTPUT_DIR / "predictions.csv", index=False)
    result[result.severity > 0].to_csv(OUTPUT_DIR / "alerts.csv", index=False)
    latest = result.sort_values("cycle").groupby("machine_id").tail(1)
    latest.to_csv(OUTPUT_DIR / "latest_status.csv", index=False)
    print(latest[["machine_id","cycle","failure_probability","predicted_rul","status","alert"]].to_string(index=False))
    dashboard = write_dashboard(result)
    print(f"Open {dashboard} in your browser.")
    if publish:
        from .influx import write_predictions
        write_predictions(result)
    return result

def demo(publish=False):
    path = DATA_DIR / "training_fleet.csv"
    if not path.exists():
        path = DATA_DIR / "holdout_fleet.csv"
    if not path.exists():
        raise FileNotFoundError("Train first with: python -m maintenance train")
    df = pd.read_csv(path)
    # End at diverse operating ages so the dashboard shows healthy and at-risk machines.
    parts = []
    for i, (_, sub) in enumerate(df.groupby("machine_id", sort=True)):
        trim = [60, 28, 4, 12, 0][i % 5]
        parts.append(sub.iloc[:len(sub)-trim] if trim else sub)
    replay = inject_anomalies(pd.concat(parts, ignore_index=True))
    return persist_predictions(replay, publish)

def main():
    parser = argparse.ArgumentParser(description="Predictive maintenance ML lab")
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ["generate", "train", "run"]:
        p = sub.add_parser(command)
        p.add_argument("--machines", type=int, default=DEFAULT_MACHINES)
        p.add_argument("--seed", type=int, default=SEED)
        if command != "generate":
            p.add_argument("--epochs", type=int, default=8)
        if command == "run":
            p.add_argument("--publish", action="store_true")
    p = sub.add_parser("demo"); p.add_argument("--publish", action="store_true")
    p = sub.add_parser("predict"); p.add_argument("--input", type=Path, required=True); p.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    if args.command == "generate":
        generate(args.machines, args.seed)
    elif args.command in ["train","run"]:
        from .train import train_models
        train_models(args.machines, args.epochs, args.seed)
        if args.command == "run":
            demo(args.publish)
    elif args.command == "demo":
        demo(args.publish)
    else:
        persist_predictions(validate_sensor_data(pd.read_csv(args.input)), args.publish)

if __name__ == "__main__":
    main()
