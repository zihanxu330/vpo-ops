"""One exposure vs 131 independent exposures. All data are generated locally."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns
import numpy as np

from . import Detector, __version__
from .core import _batch_input, _pack_batch, _decode_batch


def fixture():
    # 131 blocks of 8 x 8 x 12. Remove four or five diagonal interior
    # targets from each while keeping all their projection lines alive.
    cube = np.indices((8, 8, 12), dtype=np.int32).reshape(3, -1).T
    arrays, offsets, answers = [], [0], []
    for h in range(131):
        shift = np.array([h % 7 - 3, h % 5 - 2, h % 11 * 6 - 30], dtype=np.int32)
        n = 5 if h < 84 else 4
        drop = np.arange(1, n+1) * (8*12 + 12 + 1)
        answers.append(tuple(map(tuple, (cube[drop]+shift).tolist())))
        arrays.append(np.delete(cube, drop, axis=0) + shift)
        offsets.append(offsets[-1] + len(arrays[-1]))
    return np.ascontiguousarray(np.concatenate(arrays)), np.array(offsets), tuple(answers)


def digest(data):
    import hashlib
    h = hashlib.sha256()
    for a in data:
        h.update(a.astype("<i8", copy=False).tobytes())
    return h.hexdigest()


def stats(samples):
    values = np.array(samples, dtype=float)
    if not len(values) or not np.isfinite(values).all() or np.min(values) < 0:
        raise ValueError("invalid timing sample")
    p50, p95, p99 = np.percentile(values, [50, 95, 99])
    return dict(n=len(samples), median_ms=float(p50), p95_ms=float(p95), p99_ms=float(p99),
                max_ms=float(max(samples)), over_60hz=int(np.count_nonzero(values > 1000/60)),
                samples_ms=samples)


def _measure(fn, answer, repeats):
    for _ in range(3):
        if fn() != answer:
            raise RuntimeError("warmup result mismatch")
    times = []
    for _ in range(repeats):
        begin = perf_counter_ns()
        got = fn()
        times.append((perf_counter_ns() - begin)/1e6)
        if got != answer:
            raise RuntimeError("timed result mismatch")
    return stats(times)


def _stages(device, points, offsets, expected):
    result = {}
    t = perf_counter_ns()
    buf, first, words, axes = _pack_batch(*_batch_input(points, offsets))
    result["pack_ms"] = (perf_counter_ns()-t)/1e6
    device.launch(buf, first, words, result)
    t = perf_counter_ns()
    got = _decode_batch(buf[first:], words, axes)
    result["decode_ms"] = (perf_counter_ns()-t)/1e6
    if got != expected:
        raise RuntimeError("instrumented output mismatch")
    return result


def profile(backend, repeats=31):
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    pts, offsets, expected = fixture()
    groups = tuple(pts[a:b] for a, b in zip(offsets, offsets[1:]))
    if len(pts) != 100000 or sum(map(len, expected)) != 608:
        raise RuntimeError("bad fixture")
    with Detector("cpu") as ref:
        if ref.detect_batch(pts, offsets) != expected:
            raise RuntimeError("reference mismatch")
    result = dict(version=__version__, backend=backend, input_sha256=digest([pts, offsets]),
                  targets=len(pts), exposures=len(groups), ghosts=608)
    with Detector(backend) as op:
        result["batch"] = _measure(lambda: op.detect_batch(pts, offsets), expected, repeats)
        if backend != "cpu":
            result["runtime"] = op._device.info()
            result["separate"] = _measure(lambda: tuple(op.detect(g) for g in groups), expected, repeats)
            run = lambda: _stages(op._device, pts, offsets, expected)
            run()
            samples = [run() for _ in range(min(15, repeats))]
            result["diagnostics"] = {k: stats([s[k] for s in samples]) for k in samples[0]}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["cpu", "hip", "cuda"], required=True)
    parser.add_argument("--repeats", type=int, default=31)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("select a fresh report path")
    report = profile(args.backend, args.repeats)
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
