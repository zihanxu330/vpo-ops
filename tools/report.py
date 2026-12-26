"""Verify a device acceptance JSON and summarize its detection timings offline."""
import argparse
from decimal import Decimal, ROUND_HALF_UP, localcontext
import json
import math
from pathlib import Path
import re

from vpo_ops import __version__
from vpo_ops.build import _source_hash
from vpo_ops.profile import digest, fixture, stats


STAGES = {
    "pack_ms": "Host packing",
    "upload_call_ms": "Upload call",
    "kernel_event_ms": "Kernel event",
    "download_call_ms": "Download call",
    "decode_ms": "Host decoding",
}


def require(test, reason):
    if not test:
        raise ValueError(reason)


def timing(value):
    # JSON true and false compare equal to 1 and 0 in Python.
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def samples(values):
    require(isinstance(values, list) and values and all(map(timing, values)),
            "expected a nonempty list of finite, nonnegative timings")
    return stats(values)


def check_row(row, n):
    require(type(row["n"]) is int and row["n"] == n and len(row["samples_ms"]) == n,
            "wrong timing sample count")
    require(type(row["over_60hz"]) is int, "invalid over-budget count")
    expected = samples(row["samples_ms"])
    # Percentile interpolation may round differently across NumPy builds.
    for key in ("median_ms", "p95_ms", "p99_ms"):
        require(timing(row[key]) and math.isclose(expected[key], row[key],
                                                  rel_tol=1e-12, abs_tol=1e-12),
                f"inconsistent {key}")
        expected[key] = row[key]
    require(timing(row["max_ms"]) and expected == row, "inconsistent timing summaries")


def validate(report, backend):
    """Check a JSON-decoded report. Consistency alone cannot authenticate hardware."""
    try:
        _validate(report, backend)
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"invalid or missing report field: {exc}") from exc


def _validate(report, backend):
    require(backend in ("cuda", "hip"), "hardware backend required")
    require(report["mode"] == "device-acceptance" and report["version"] == __version__,
            "wrong report type or version")
    require(report["backend"] == backend and report["passed"] is True
            and report["device_tests"] == "passed", "device tests incomplete")
    require(type(report["random_cases"]) is int and report["random_cases"] == 65
            and type(report["targets"]) is int and report["targets"] == 100000
            and report["ghosts"] == [[0, 0, 0]] and all(type(v) is int for v in report["ghosts"][0]),
            "wrong single-exposure result")
    module = report["module"]
    require(module["backend"] == backend and module["source"] == _source_hash(backend)
            and re.fullmatch(r"[a-f0-9]{64}", module["binary"]), "unexpected module")
    regex = r"gfx[0-9][0-9a-f]{2,3}" if backend == "hip" else r"sm_[0-9]{2,3}[af]?"
    require(re.fullmatch(regex, module["arch"]), "wrong architecture")
    times = report["sample_ms"]
    require(timing(report["median_ms"]) and samples(times)["median_ms"] == report["median_ms"],
            "single-exposure median mismatch")
    p = report["profile"]
    require(p["backend"] == backend and p["version"] == __version__
            and p["input_sha256"] == digest(fixture()[:2]), "wrong benchmark")
    counts = p["targets"], p["exposures"], p["ghosts"]
    require(all(type(v) is int for v in counts) and counts == (100000, 131, 608),
            "wrong batched exposure result")
    runtime = p["runtime"]
    api = "hipRuntimeGetVersion" if backend == "hip" else "cuDriverGetVersion"
    require(isinstance(runtime["device"], str) and runtime["device"].strip()
            and runtime["version_api"] == api and type(runtime["version_value"]) is int
            and runtime["version_value"] > 0, "missing device information")
    for key in ("separate", "batch"):
        check_row(p[key], len(times))
    for key in STAGES:
        check_row(p["diagnostics"][key], min(len(times), 15))


def summary(report):
    """Format a validated record, keeping wall times and separate diagnostics apart."""
    p = report["profile"]
    batch = p["batch"]
    ratio = (f'{p["separate"]["median_ms"] / batch["median_ms"]:.2f}x'
             if batch["median_ms"] else "n/a")
    lines = [
        f'Consistent report: {p["runtime"]["device"]} ({report["module"]["arch"]})',
        f'Detection only | {p["targets"]:,} targets | {p["exposures"]} exposures | {p["ghosts"]} ghosts',
        "Path                 P50 ms   P95 ms   P99 ms   Max ms   > 1/60 s",
    ]

    # Round decimal ties consistently with the published tables.
    columns = ("median_ms", "p95_ms", "p99_ms", "max_ms")
    with localcontext() as ctx:
        ctx.rounding = ROUND_HALF_UP
        for key, label in (("separate", "131 calls"), ("batch", "One batch")):
            row = p[key]
            values = " ".join(f"{Decimal(str(row[k])):8.3f}" for k in columns)
            lines.append(f'{label:18} {values}   {row["over_60hz"]}/{row["n"]}')
    lines.extend([
        f"Median ratio (131 calls / one batch): {ratio}",
        "",
        f'Separate synchronized diagnostics (n={p["diagnostics"]["pack_ms"]["n"]}, medians)',
    ])
    for key, label in STAGES.items():
        lines.append(f'{label:18} {p["diagnostics"][key]["median_ms"] * 1000:9.3f} us')
    lines.append("These intervals come from a separate pass. Do not sum their medians.")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("backend", choices=["cuda", "hip"])
    ap.add_argument("path", type=Path)
    args = ap.parse_args()
    try:
        report = json.loads(args.path.read_text(encoding="utf-8"))
        validate(report, args.backend)
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    print(summary(report))


if __name__ == "__main__":
    main()
