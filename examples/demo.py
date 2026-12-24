"""Generate a self-contained viewer from four checked detector outputs."""

import argparse
import json
from pathlib import Path

from vpo_ops import detect_ghosts


ORIGIN = (0, 0, 0)
TRIO = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
# Each tuple lists targets, the probe coordinates, and the expected ghost set.
CASES = (
    (TRIO, (ORIGIN,), (ORIGIN,)),
    (TRIO[:2], (ORIGIN,), ()),
    (TRIO + (ORIGIN,), (ORIGIN,), ()),
    (
        ((-2, 1, 1), (-1, 2, 1), (-1, 1, 2),
         (2, -1, -1), (1, -2, -1), (1, -1, -2)),
        ((-1, 1, 1), (1, -1, -1)),
        ((-1, 1, 1), (1, -1, -1)),
    ),
)


def render(backend):
    scenes = []
    for i, (points, probes, expected) in enumerate(CASES):
        ghosts = detect_ghosts(points, backend=backend)
        if ghosts != expected:
            raise RuntimeError(f"Case {i + 1} expected {expected}, got {ghosts}")
        scenes.append({"targets": points, "probes": probes, "ghosts": ghosts})
    data = json.dumps({"backend": backend, "scenes": scenes}).replace("<", "\\u003c")
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    return template.replace("__VPO_DATA__", data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "cuda", "hip"), default="cpu")
    parser.add_argument("--output", type=Path, default=Path("demo.html"))
    opts = parser.parse_args()
    if opts.output.resolve() == Path(__file__).with_name("viewer.html").resolve():
        parser.error("Choose an output path different from the source template.")
    html = render(opts.backend)
    opts.output.write_text(html, encoding="utf-8")
    print(f"Verified {len(CASES)} cases on {opts.backend}. Open {opts.output} locally.")


if __name__ == "__main__":
    main()
