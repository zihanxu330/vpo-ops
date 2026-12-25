"""Check the bundled HIP record on CPU and exercise the two-slot example."""
import json
from pathlib import Path
import unittest

from examples.exposure import replay
from tools.report import validate
from vpo_ops import Detector


class RadeonRecordTests(unittest.TestCase):
    def test_same_points_two_slots(self):
        with Detector("cpu") as op:
            before, after = replay(op)
        self.assertEqual(before[0], ((121, -282, 120),))
        self.assertEqual(after, ((), ()))

    def test_published_run(self):
        root = Path(__file__).resolve().parents[1]
        report = json.loads((root / "docs/hip-gfx1100.json").read_text("utf8"))
        validate(report, "hip")
        self.assertEqual(report["module"]["arch"], "gfx1100")
        p = report["profile"]
        self.assertEqual((p["batch"]["n"], p["separate"]["n"]), (101, 101))
        self.assertAlmostEqual(p["separate"]["median_ms"] / p["batch"]["median_ms"],
                               4.78, places=2)
