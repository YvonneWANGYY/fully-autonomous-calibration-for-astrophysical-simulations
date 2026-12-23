import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autocalibration.sage import ObservableLoss, replay


class SageReplayTests(unittest.TestCase):
    def test_measured_tables(self):
        from autocalibration.measurements import reproduce_sage, reproduce_hydro
        rows = list(reproduce_sage())
        self.assertEqual([r["evaluation"] for r in rows[1:]], [36, 34, 46, 49, 40, 40])
        self.assertAlmostEqual(rows[5]["L8"], 0.0939413368)
        hydro = list(reproduce_hydro())
        self.assertEqual([r["cost"] for r in hydro], [145451, 101817, 95710, 1700662, 1701028, 60853])
        self.assertAlmostEqual(hydro[-1]["error_ratio"], 6.22284829)
        self.assertLess(list(reproduce_hydro(0))[2]["error"], hydro[2]["error"])

    def test_legacy_table(self):
        rows = list(replay(ROOT / "src/autocalibration/paper_sage"))
        expected = [(0.090493, 0.139199), (0.06267, 0.112786), (0.05632, 0.108483),
                    (0.085354, 0.159492), (0.049506, 0.109645), (0.065361, 0.091649),
                    (0.05314, 0.105025)]
        self.assertEqual([(round(r["L5"], 6), round(r["L8"], 6)) for r in rows], expected)

    def test_full_coverage_required(self):
        target = {"target_observational_metrics": [
            {"metric_id": key, "observable": "a", "value": value}
            for key, value in [("x", 1), ("y", 3)]
        ]}
        loss = ObservableLoss(target)
        self.assertEqual(loss({"x": 1, "y": 5}), 2)
        self.assertTrue(math.isinf(loss({"x": 1})))
