import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autocalibration.cli import run


class LocalRunnerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root / "problem.json"
        self.wrapper = self.root / "model.py"
        self.wrapper.write_text(
            "import json, sys\nx = json.load(sys.stdin)['x']\n"
            "print(json.dumps({'response': 2 * x}))\n"
        )
        self.path.write_text(json.dumps({
            "parameters": [{"name": "x", "lower": 1, "upper": 10, "scale": "log"}],
            "target": {"response": 5}, "simulator": ["{python}", "model.py"],
            "initial_samples": 3, "adaptive_steps": 2, "candidate_pool_size": 9, "seed": 3,
        }))

    def test_custom_problem_replays_and_reports_best_measured_loss(self):
        first = self.root / "first"
        result = run(self.path, first)
        second = self.root / "second"
        run(self.path, second)
        self.assertEqual((first / "evaluations.jsonl").read_bytes(),
                         (second / "evaluations.jsonl").read_bytes())
        rows = [json.loads(line) for line in (first / "evaluations.jsonl").read_text().splitlines()]
        self.assertEqual([row["kind"] for row in rows], ["initial_lhs"] * 3 + ["adaptive"] * 2)
        for row in rows:
            self.assertAlmostEqual(row["loss"], (2 * row["parameters"]["x"] - 5) ** 2)
        self.assertEqual(result["best_observed"], min(rows, key=lambda row: row["loss"]))
        with self.assertRaises(FileExistsError):
            run(self.path, first)

    def test_measured_return_and_reselection(self):
        from autocalibration.cli import measured_choice
        problem = json.loads(self.path.read_text())
        problem["return_mode"] = "measured"
        self.path.write_text(json.dumps(problem))
        output = self.root / "measured"
        result = run(self.path, output)
        self.assertEqual(result["returned_simulation"], result["best_observed"])
        self.assertEqual(result["evaluations"], 5)

        rows = [
            dict(evaluation=1, kind="imported", loss=1, metrics={"time": 8}),
            dict(evaluation=2, kind="adaptive", loss=2, metrics={"time": 3}),
            dict(evaluation=3, kind="final_recommendation", loss=0, metrics={"time": 2}),
        ]
        (output / "evaluations.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        cost = {"metric": "time", "beta": 1}
        self.assertEqual(measured_choice(output, cost, 1), rows[1])
        self.assertEqual(measured_choice(output, cost, 0), rows[0])

    def test_failed_simulator_preserves_completed_rows(self):
        self.wrapper.write_text(
            "from pathlib import Path\n"
            "marker = Path('started')\n"
            "if marker.exists(): raise SystemExit(3)\n"
            "marker.touch()\nimport json\nprint(json.dumps({'response': 4}))\n"
        )
        output = self.root / "failed"
        with self.assertRaisesRegex(ValueError, "evaluation 2 failed"):
            run(self.path, output)
        self.assertEqual(len((output / "evaluations.jsonl").read_text().splitlines()), 1)
        self.assertFalse((output / "summary.json").exists())
