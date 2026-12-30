"""Optional slower full pipeline test when dependencies are installed."""
import importlib.util
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import os
import subprocess
import sys

@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("xgboost"),
                     "PyTorch and XGBoost are required for this test")
class ModelSmokeTest(unittest.TestCase):
    def test_end_to_end(self):
        import pandas as pd
        with tempfile.TemporaryDirectory() as tmp:
            env = {**os.environ, "MAINTENANCE_HOME": tmp}
            root = Path(__file__).resolve().parents[1]
            subprocess.run([sys.executable, "-m", "maintenance", "run", "--machines", "12",
                            "--epochs", "1"], cwd=root, env=env, check=True, timeout=300,
                           stdout=subprocess.DEVNULL)
            output = Path(tmp)/"output"
            for name in ("metrics.json","predictions.csv","alerts.csv","latest_status.csv","dashboard.html"):
                self.assertTrue((output/name).is_file())
            df = pd.read_csv(output/"predictions.csv")
            self.assertTrue(df.failure_probability.between(0,1).all())
            self.assertTrue(df.predicted_rul.between(0,125).all())
            self.assertTrue(df.anomaly.isin([0,1]).all())
            self.assertTrue(df.status.isin(["Healthy", "Warning", "Critical"]).all())
            self.assertFalse(df.empty)

if __name__ == "__main__":
    unittest.main()
