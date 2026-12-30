"""Shared configuration. Runtime files are kept separate from source."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOME = Path(os.environ.get("MAINTENANCE_HOME", ROOT / "runtime"))
SENSORS = ["temperature", "vibration", "pressure", "rpm"]
WINDOW = 16
HORIZON = 20
SEED = 42
DEFAULT_MACHINES = 100
MODEL_DIR = HOME / "models"
DATA_DIR = HOME / "data"
OUTPUT_DIR = HOME / "output"
RUL_LIMIT = 125

def ensure_dirs():
    for path in (MODEL_DIR, DATA_DIR, OUTPUT_DIR):
        path.mkdir(parents=True, exist_ok=True)
