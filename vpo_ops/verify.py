"""Reproducible correctness and wall-time smoke benchmark for one backend."""
import argparse
import json
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np
from . import __version__, Detector, detect_ghosts
from .build import module_file


def block():
    # Remove one interior voxel and add an isolated target. No RNG or private fixtures.
    points = [(x, y, z) for x in range(-25, 25) for y in range(-25, 25)
              for z in range(-20, 20) if (x, y, z) != (0, 0, 0)]
    return points + [(101, 103, 107)]


def verify(backend, repeats=5):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    pts = np.asarray(block(), dtype=np.int32)
    reference = detect_ghosts(pts)
    if reference != ((0, 0, 0),) or len(pts) != 100000:
        raise RuntimeError("invalid fixture")
    rng = np.random.default_rng(20261224)
    timings = []
    with Detector(backend) as detector:
        for n in range(1, 66):
            sample = rng.integers(-9, 10, (n*3, 3))
            if detector.detect(sample) != detect_ghosts(sample):
                raise RuntimeError(f"CPU mismatch in case {n}")
        if detector.detect(pts) != reference:
            raise RuntimeError("warmup mismatch")
        for _ in range(repeats):
            start = perf_counter_ns()
            got = detector.detect(pts)
            timings.append((perf_counter_ns() - start)/1e6)
            if got != reference:
                raise RuntimeError("inconsistent result")
    result = dict(version=__version__, backend=backend, python=platform.python_version(),
                  system=platform.system(), numpy=np.__version__, random_cases=65,
                  targets=len(pts), ghosts=reference, sample_ms=timings,
                  median_ms=float(np.median(timings)), passed=True)
    if backend != "cpu":
        path = module_file(backend).with_suffix(".json")
        result["module"] = json.loads(path.read_text(encoding="utf-8"))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["cpu", "cuda", "hip"], required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args()
    if opts.output and opts.output.exists():
        parser.error("select a fresh report path")
    report = json.dumps(verify(opts.backend, opts.repeats), indent=2)
    if opts.output:
        with opts.output.open("x", encoding="utf-8") as stream:
            stream.write(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
