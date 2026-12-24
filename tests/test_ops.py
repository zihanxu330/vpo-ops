import itertools
import os
import random
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from vpo_ops import detect_ghosts, Detector
from vpo_ops.build import command
from vpo_ops.core import _pack, _pack_array, _decode

TRIO = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]


def brute(points):
    pts = set(points)
    return tuple(sorted((x, y, z) for x, y, z in itertools.product(*map(set, zip(*pts)))
        if (x, y, z) not in pts and any(a == x and b == y for a,b,c in pts)
        and any(b == y and c == z for a,b,c in pts)
        and any(a == x and c == z for a,b,c in pts))) if pts else ()


def emulate(pts):
    if not len(pts):
        return ()
    if isinstance(pts, np.ndarray):
        data, first, words, xy, zs = _pack_array(pts)
    else:
        data, first, words, xy, zs = _pack(set(pts))
    for i in range(len(data)-first):
        r, w = divmod(i, words)
        data[first+i] = data[data[r*2]+w] & data[data[r*2+1]+w] & ~data[first+i]
    return _decode(data[first:], words, xy, zs)


class Tests(unittest.TestCase):
    def test_exhaustive_cube(self):
        cube = list(itertools.product((0, 1), repeat=3))
        for subset in range(256):
            pts = [p for i,p in enumerate(cube) if subset >> i & 1]
            self.assertEqual(detect_ghosts(pts), brute(pts))
            self.assertEqual(emulate(pts), brute(pts))

    def test_matrix_compression(self):
        for dtype in ("int8", "int16", "int32", "int64", "uint8", "uint64", ">i2"):
            a = np.iinfo(dtype)
            for small, big in [(a.min, a.max), (a.max-1, a.max), (a.min, a.min+1)]:
                pts = np.array([[big,small,small], [small,big,small],
                                [small,small,big], [small,small,big]], dtype=dtype)[::-1]
                self.assertEqual(emulate(pts), ((small,small,small),))
                self.assertEqual(emulate(pts), detect_ghosts(pts))

    def test_contract(self):
        self.assertEqual(detect_ghosts(iter(TRIO*2)), ((0, 0, 0),))
        self.assertEqual(detect_ghosts(np.array(TRIO, dtype=np.int64)), ((0, 0, 0),))
        self.assertEqual(detect_ghosts(TRIO + [(0, 0, 0)]), ())
        self.assertEqual(detect_ghosts([]), ())
        for bad in [[(0,1)], [(1,2,3,4)], [(2.0,0,0)], [(True,1,2)], np.empty((0,4))]:
            with self.assertRaises((TypeError, ValueError)):
                detect_ghosts(bad)
        with self.assertRaises(ValueError):
            detect_ghosts([], backend="auto")

    def test_lifetime(self):
        d = Detector()
        with self.assertRaises(RuntimeError):
            d.detect([])
        with d:
            with self.assertRaises(RuntimeError):
                d.__enter__()
        with self.assertRaises(RuntimeError):
            d.detect([])

    def test_negative_sparse_and_word_boundary(self):
        for n in (31, 32, 33, 63, 64, 65, 97):
            pts = [(0,1,z * 10**24) for z in range(-n, 0)] + [(1,0,-10**24),(0,0,0)]
            self.assertEqual(emulate(pts), ((0,0,-10**24),))
            self.assertEqual(detect_ghosts(pts), emulate(pts))

    def test_no_silent_fallback(self):
        with TemporaryDirectory() as root, patch.dict(os.environ, VPO_OPS_DIR=root):
            for backend in ("cuda", "hip"):
                with self.assertRaisesRegex(RuntimeError, "Missing"):
                    detect_ghosts([], backend=backend)

    def test_compiler_flags(self):
        self.assertIn("--genco", command("hip", "gfx942", "hipcc", Path("out")))
        self.assertIn("--ptx", command("cuda", "sm_89", "nvcc", Path("out")))
        with self.assertRaises(ValueError):
            command("hip", "../../etc", "hipcc", Path("out"))

    def test_limits(self):
        with patch("vpo_ops.core._MAX_WORDS", 1), self.assertRaises(MemoryError):
            _pack(TRIO)
        with patch("vpo_ops.core._MAX_GHOSTS", 0):
            for fn in [detect_ghosts, emulate]:
                with self.assertRaises(MemoryError):
                    fn(TRIO)

    def test_small_random(self):
        rng = random.Random(718)
        for _ in range(45):
            pts = [tuple(rng.randrange(-3, 3) for _ in range(3)) for _ in range(25)]
            self.assertEqual(detect_ghosts(pts), brute(pts))
            self.assertEqual(emulate(pts), brute(pts))

    @unittest.skipUnless(os.getenv("VPO_TEST_BACKEND"), "set VPO_TEST_BACKEND=cuda or hip")
    def test_real_device(self):
        backend = os.environ["VPO_TEST_BACKEND"]
        self.assertIn(backend, ("cuda", "hip"))
        with Detector(backend) as detector:
            for n in (1,31,32,33,64,65,127,128,129):
                pts = [(0,1,z) for z in range(n)] + [(1,0,z) for z in range(n)] + [(0,0,-1)]
                self.assertEqual(detector.detect(pts), tuple((0,0,i) for i in range(n)))
                self.assertEqual(detector.detect(np.asarray(pts)), tuple((0,0,i) for i in range(n)))
                self.assertEqual(detector.detect(TRIO), ((0,0,0),))
                self.assertEqual(detector.detect([]), ())


if __name__ == "__main__":
    unittest.main()
