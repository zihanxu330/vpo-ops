import copy
import unittest
from vpo_ops import __version__
from vpo_ops.build import _source_hash
from vpo_ops.profile import digest, fixture, stats
from tools.report import validate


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
