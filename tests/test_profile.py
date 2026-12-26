import copy
import json
from pathlib import Path
import subprocess
import sys
import unittest

from vpo_ops import __version__
from vpo_ops.build import _source_hash
from vpo_ops.profile import digest, fixture, stats
from tools.report import summary, validate


class ReportTests(unittest.TestCase):
    def test_nonfinite_and_empty(self):
        for times in [[], [float("nan")], [float("inf")], [-1]]:
            with self.assertRaises(ValueError):
                stats(times)
        self.assertEqual(stats([1, 17])["over_60hz"], 1)

    def test_inconsistent_results(self):
        times = [1, 2, 3]
        row = stats(times)
        diag = {k: row.copy() for k in ("pack_ms", "upload_call_ms", "kernel_event_ms",
                                        "download_call_ms", "decode_ms")}
        report = dict(version=__version__, mode="device-acceptance", backend="hip",
            passed=True, device_tests="passed", random_cases=65, targets=100000,
            ghosts=[[0,0,0]], sample_ms=times, median_ms=2,
            module=dict(backend="hip", arch="gfx942", source=_source_hash("hip"), binary="f"*64),
            profile=dict(version=__version__, backend="hip", input_sha256=digest(fixture()[:2]),
                targets=100000, exposures=131, ghosts=608, batch=row.copy(), separate=row.copy(),
                runtime=dict(device="mock device", version_api="hipRuntimeGetVersion", version_value=1),
                diagnostics=diag))
        validate(report, "hip")
        with self.assertRaises(ValueError):
            validate(report, "cuda")
        for field in ["mode", "passed", "version", "targets"]:
            with self.assertRaises(ValueError):
                validate(dict(report, **{field: False}), "hip")
        bad = copy.deepcopy(report)
        bad["profile"]["batch"]["p99_ms"] += 1e-15
        validate(bad, "hip")
        bad["profile"]["batch"]["p99_ms"] += 2
        with self.assertRaises(ValueError):
            validate(bad, "hip")
        bad = copy.deepcopy(report)
        bad["profile"]["batch"]["over_60hz"] += 1
        with self.assertRaises(ValueError):
            validate(bad, "hip")

    def test_invalid_json_types(self):
        # Booleans and numeric strings can survive conversion to NumPy floats.
        path = Path(__file__).resolve().parents[1] / "docs/hip-gfx1100.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        batch = report["profile"]["batch"]
        i = batch["samples_ms"].index(min(batch["samples_ms"]))
        for keys, invalid in (
            (("sample_ms", 0), "4.5"),
            (("profile", "batch", "samples_ms", i), True),
            (("profile", "batch", "samples_ms", i), [1]),
            (("profile", "batch", "over_60hz"), False),
            (("profile", "runtime", "version_value"), True),
            (("profile", "separate", "n"), 101.0),
            (("profile", "diagnostics", "decode_ms", "samples_ms"), []),
            (("ghosts", 0, 0), False),
            (("module", "arch"), None),
        ):
            with self.subTest(keys=keys, value=invalid), self.assertRaises(ValueError):
                bad = copy.deepcopy(report)
                obj = bad
                for key in keys[:-1]:
                    obj = obj[key]
                obj[keys[-1]] = invalid
                validate(bad, "hip")

    def test_summary_handles_zero_and_large_values(self):
        path = Path(__file__).resolve().parents[1] / "docs/hip-gfx1100.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        times = [0] * len(report["sample_ms"])
        times[-1] = 1e25
        report["profile"]["batch"] = stats(times)
        validate(report, "hip")
        output = summary(report)
        self.assertIn("Median ratio (131 calls / one batch): n/a", output)
        self.assertIn("10000000000000000000000000.000", output)

    def test_cli_tables(self):
        for backend, filename, separate, batch, ratio in (
            ("cuda", "cuda-sm89.json", "21.031 29.180 37.380 37.397 99/101",
             "7.399 8.829 9.513 10.017 0/101", "2.84x"),
            ("hip", "hip-gfx1100.json", "21.445 21.671 21.824 21.827 101/101",
             "4.490 4.568 5.017 5.038 0/101", "4.78x"),
        ):
            with self.subTest(backend=backend):
                run = subprocess.run(
                    [sys.executable, "-m", "tools.report", backend, "docs/" + filename],
                    cwd=Path(__file__).resolve().parents[1], check=True,
                    stdout=subprocess.PIPE, text=True,
                )
                output = " ".join(run.stdout.split())
                self.assertIn("131 calls " + separate, output)
                self.assertIn("One batch " + batch, output)
                self.assertIn("Median ratio (131 calls / one batch): " + ratio, output)
                self.assertIn("Separate synchronized diagnostics (n=15", output)
                if backend == "hip":
                    self.assertIn("Host packing 3621.345 us", output)
                    self.assertIn("Kernel event 13.480 us", output)
