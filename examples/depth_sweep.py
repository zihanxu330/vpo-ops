"""Show how sharing depth coordinates changes GPU buffer sizes, using a CPU by default."""
import argparse

from vpo_ops import Detector
from vpo_ops.core import _pack_batch
from vpo_ops.profile import _measure, fixture


def layouts():
    """Translate each exposure along Z, keeping its local geometry intact."""
    points, offsets, expected = fixture()
    yield "original", points, offsets, expected
    for name, stride in (("aligned", 0), ("disjoint", 12)):
        shifted = points.copy()
        answers = []
        for i, (a, b) in enumerate(zip(offsets, offsets[1:])):
            z = shifted[a:b, 2]
            delta = stride * i - int(z.min())
            z += delta
            answers.append(tuple((x, y, depth + delta) for x, y, depth in expected[i]))
        yield name, shifted, offsets, tuple(answers)


def split(points, offsets, limit):
    """Return views of consecutive whole exposures and their rebased offsets."""
    if limit < 1:
        raise ValueError("expected a positive exposure limit")
    for start in range(0, len(offsets) - 1, limit):
        cuts = offsets[start:start + limit + 1]
        yield points[cuts[0]:cuts[-1]], cuts - cuts[0]


def sizes(chunks):
    """Largest packed buffer, total upload and total readback, in bytes."""
    peak = upload = readback = 0
    for points, offsets in chunks:
        buf, first, _, _ = _pack_batch(points, offsets)
        peak = max(peak, buf.nbytes)
        upload += buf.nbytes
        readback += buf[first:].nbytes
    return peak, upload, readback


def detect(op, chunks):
    return tuple(group for points, cuts in chunks for group in op.detect_batch(points, cuts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["cpu", "cuda", "hip"], default="cpu")
    parser.add_argument("--repeats", type=int, default=31, help="timed passes on a GPU")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    measure = args.backend != "cpu"
    print("Requested GPU buffer sizes in bytes. Checking every slot with", args.backend)
    print("Layout      Calls       Peak     Upload   Readback" +
          ("     P50 ms     P99 ms" if measure else ""))
    with Detector(args.backend) as op:
        for name, points, offsets, expected in layouts():
            for limit in (len(expected), 16):
                chunks = tuple(split(points, offsets, limit))
                peak, upload, readback = sizes(chunks)
                if detect(op, chunks) != expected:
                    raise RuntimeError(f"incorrect result for {name}, limit {limit}")
                line = f"{name:10} {len(chunks):6} {peak:10} {upload:10} {readback:10}"
                if measure:
                    # Time the complete set of 131 exposures, including result assembly.
                    row = _measure(lambda: detect(op, chunks), expected, args.repeats)
                    line += f' {row["median_ms"]:10.3f} {row["p99_ms"]:10.3f}'
                print(line)


if __name__ == "__main__":
    main()
