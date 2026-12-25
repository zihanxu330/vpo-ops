"""Replay an isolated three-target conflict and check the effect of a new slot."""
import argparse
from vpo_ops import Detector


def replay(detector):
    # Each target supplies one beam through (121, -282, 120).
    x = (-180, -282, 120)
    y = (121, -10, 120)
    z = (121, -282, -115)
    # Target order allows us to move x from the first slot to the second
    # by changing one boundary. Coordinates and point count stay identical.
    points = [y, z, x]
    before = detector.detect_batch(points, [0, 3, 3])
    after = detector.detect_batch(points, [0, 2, 3])
    if before != (((121, -282, 120),), ()) or after != ((), ()):
        raise RuntimeError("Unexpected detector output")
    return before, after


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("cpu", "hip", "cuda"), default="cpu")
    with Detector(p.parse_args().backend) as op:
        first, second = replay(op)
    print("Same three targets, two exposure slots")
    print("Before", first)
    print("After ", second)
