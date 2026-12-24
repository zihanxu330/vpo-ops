"""Consistency checks for local acceptance JSON. This does not authenticate a device."""
import argparse
import json
import math
from pathlib import Path
import re

from vpo_ops import __version__
from vpo_ops.build import _source_hash
from vpo_ops.profile import digest, fixture, stats


def require(test, reason):
    if not test:
        raise ValueError(reason)


def validate(report, backend):
    require(backend in ("cuda", "hip"), "hardware backend required")
    require(report["mode"] == "device-acceptance" and report["version"] == __version__,
            "wrong report type or version")
    require(report["backend"] == backend and report["passed"] is True
            and report["device_tests"] == "passed", "device tests incomplete")
    require(report["random_cases"] == 65 and report["targets"] == 100000
            and report["ghosts"] == [[0, 0, 0]], "wrong single-exposure result")
    module = report["module"]
    require(module["backend"] == backend and module["source"] == _source_hash(backend)
            and re.fullmatch(r"[a-f0-9]{64}", module["binary"]), "unexpected module")
    regex = r"gfx[0-9][0-9a-f]{2,3}" if backend == "hip" else r"sm_[0-9]{2,3}[af]?"
    require(re.fullmatch(regex, module["arch"]), "wrong architecture")
    times = report["sample_ms"]
    require(stats(times)["median_ms"] == report["median_ms"], "single-exposure median mismatch")
    p = report["profile"]
    require(p["backend"] == backend and p["version"] == __version__
            and p["input_sha256"] == digest(fixture()[:2]), "wrong benchmark")
    require((p["targets"], p["exposures"], p["ghosts"]) == (100000, 131, 608),
            "wrong batched exposure result")
    runtime = p["runtime"]
    api = "hipRuntimeGetVersion" if backend == "hip" else "cuDriverGetVersion"
    require(runtime["device"].strip() and runtime["version_api"] == api
            and runtime["version_value"] > 0, "missing device information")
    def checked(row, n):
        require(len(row["samples_ms"]) == n, "missing timing samples")
        expected = stats(row["samples_ms"])
        # Percentile interpolation may round differently across NumPy builds.
        for key in ("median_ms", "p95_ms", "p99_ms"):
            require(math.isclose(expected[key], row[key], rel_tol=1e-12, abs_tol=1e-12),
                    "inconsistent timing percentile")
            expected[key] = row[key]
        require(expected == row, "inconsistent timing summaries")
    for key in ("separate", "batch"):
        checked(p[key], len(times))
    for key in ("pack_ms", "upload_call_ms", "kernel_event_ms", "download_call_ms", "decode_ms"):
        checked(p["diagnostics"][key], min(len(times), 15))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("backend", choices=["cuda","hip"])
    ap.add_argument("path", type=Path)
    args = ap.parse_args()
    r = json.loads(args.path.read_text(encoding="utf-8"))
    validate(r, args.backend)
    p = r["profile"]
    print("Consistent report:", p["runtime"]["device"], "batch median", p["batch"]["median_ms"], "ms")


if __name__ == "__main__":
    main()
