import unittest
import numpy as np
import pandas as pd
from maintenance.config import SENSORS, HORIZON, RUL_LIMIT
from maintenance.data import simulate_fleet, split_machines, validate_sensor_data, inject_anomalies
from maintenance.features import feature_frame, FEATURE_NAMES

class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = simulate_fleet(12)

    def test_simulation(self):
        self.assertEqual(self.df.machine_id.nunique(), 12)
        pd.testing.assert_frame_equal(self.df, simulate_fleet(12))
        self.assertTrue((self.df.rul >= 0).all())
        self.assertTrue((self.df.rul <= RUL_LIMIT).all())
        self.assertTrue((self.df.failure_soon == (self.df.rul <= HORIZON)).all())
        self.assertTrue((self.df.groupby("machine_id").tail(1).rul == 0).all())

    def test_no_machine_leakage(self):
        train, val, test = split_machines(self.df)
        groups = [set(d.machine_id) for d in [train,val,test]]
        self.assertFalse(groups[0] & groups[1])
        self.assertFalse(groups[0] & groups[2])
        self.assertFalse(groups[1] & groups[2])
        self.assertEqual(len(set.union(*groups)), 12)

    def test_features_are_causal(self):
        f = feature_frame(self.df)
        sample = self.df[self.df.machine_id == self.df.machine_id.iloc[0]].iloc[:45]
        cut = feature_frame(sample)
        pd.testing.assert_frame_equal(f.iloc[:45][FEATURE_NAMES], cut[FEATURE_NAMES])
        self.assertFalse({"failure_soon","rul"} & set(FEATURE_NAMES))
        self.assertTrue(np.isfinite(f[FEATURE_NAMES]).all().all())

    def test_validation(self):
        with self.assertRaises(ValueError):
            validate_sensor_data(pd.concat([self.df, self.df.iloc[:1]]))
        with self.assertRaises(ValueError):
            validate_sensor_data(self.df.drop(columns="vibration"))
        with self.assertRaises(ValueError):
            validate_sensor_data(self.df.drop(index=5))

    def test_injection(self):
        out = inject_anomalies(self.df)
        self.assertEqual(int(out.injected_anomaly.sum()), 3)
        self.assertNotIn("injected_anomaly", self.df.columns)

    def test_default_100_machine_split(self):
        fleet = simulate_fleet()
        self.assertEqual(fleet.machine_id.nunique(), 100)
        self.assertEqual(sorted(fleet.machine_id.unique())[0], "M-001")
        self.assertEqual(sorted(fleet.machine_id.unique())[-1], "M-100")
        train, val, test = split_machines(fleet)
        self.assertEqual(
            (train.machine_id.nunique(), val.machine_id.nunique(), test.machine_id.nunique()),
            (60, 20, 20),
        )
        groups = [set(d.machine_id) for d in (train, val, test)]
        self.assertFalse(groups[0] & groups[1])
        self.assertFalse(groups[0] & groups[2])
        self.assertFalse(groups[1] & groups[2])

if __name__ == "__main__":
    unittest.main()
