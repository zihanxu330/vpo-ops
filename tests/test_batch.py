"""Exercise duplicate, signed, empty, large and overlapping groups."""
import os
import unittest
import numpy as np

from examples import depth_sweep
from vpo_ops import Detector
from vpo_ops.profile import fixture
from vpo_ops.core import _pack_batch, _decode_batch


def software_kernel(points, cuts):
    buf, first, width, axes = _pack_batch(points, cuts)
    for i in range(len(buf)-first):
        r, w = divmod(i, width)
        buf[first+i] = buf[buf[2*r]+w] & buf[buf[2*r+1]+w] & ~buf[first+i]
    return _decode_batch(buf[first:], width, axes)


class BatchTests(unittest.TestCase):
    def test_depth_sweep(self):
        # Compare complete coordinates and slot membership across the last short chunk.
        expected_sizes = {
            "original": ((208552, 208552, 100608), (25472, 206344, 99072)),
            "aligned": ((114232, 114232, 33536), (13952, 114184, 33536)),
            "disjoint": ((2425072, 2425072, 1676800), (42752, 345616, 198144)),
        }
        with Detector("cpu") as cpu:
            for name, points, offsets, answer in depth_sweep.layouts():
                self.assertEqual((len(points), len(answer), sum(map(len, answer))),
                                 (100000, 131, 608))
                one, split = expected_sizes.pop(name)
                for limit, sizes in [(131, one), (16, split)]:
                    with self.subTest(layout=name, limit=limit):
                        chunks = tuple(depth_sweep.split(points, offsets, limit))
                        self.assertEqual(len(chunks), 1 if limit == 131 else 9)
                        self.assertEqual(depth_sweep.sizes(chunks), sizes)
                        self.assertEqual(depth_sweep.detect(cpu, chunks), answer)
                        replay = tuple(group for pts, cuts in chunks
                                       for group in software_kernel(pts, cuts))
                        self.assertEqual(replay, answer)
        self.assertFalse(expected_sizes)

    def test_isolation(self):
        pts = np.array([[0,0,1],[1,0,0],[0,1,0]], dtype=np.int32)
        with Detector() as d:
            self.assertEqual(d.detect(pts), ((0,0,0),))
            self.assertEqual(d.detect_batch(pts, [0,0,1,3,3]), ((),(),(),()))
            self.assertEqual(d.detect_batch(pts[:0], [0,0,0]), ((),()))
        self.assertEqual(software_kernel(pts, np.array([0,0,1,3,3])), ((),(),(),()))

    def test_cuts(self):
        pts = np.array([[0,0,1],[1,0,0],[0,1,0]])
        with Detector() as d:
            for cuts in [[], [0], [1,3], [0,2], [0,3,2,3], [0,0.5,3], [[0,3]],
                         np.array([0, 5, 3], dtype=np.uint64)]:
                with self.assertRaises(ValueError):
                    d.detect_batch(pts, cuts)

    def test_matches_oracle(self):
        rng = np.random.default_rng(351)
        with Detector() as d:
            for n in (1, 31, 32, 33, 130, 410, 1400):
                pts = rng.integers(-4,5,(n,3))
                pts[:,2] *= (1 << 32)
                cuts = np.sort([0,n,*rng.integers(0,n+1,5)])
                ans = tuple(d.detect(pts[a:b]) for a,b in zip(cuts,cuts[1:]))
                self.assertEqual(d.detect_batch(pts,cuts), ans)
                self.assertEqual(software_kernel(pts,cuts), ans)

    def test_full_fixture(self):
        pts, cuts, answer = fixture()
        self.assertEqual(len(pts), 100000)
        self.assertEqual(sum(map(len, answer)), 608)
        self.assertEqual(software_kernel(pts, cuts), answer)
        with Detector() as d:
            self.assertEqual(d.detect_batch(pts, cuts), answer)

    @unittest.skipUnless(os.getenv("VPO_TEST_BACKEND"), "use a real GPU")
    def test_real_batch(self):
        with Detector(os.environ["VPO_TEST_BACKEND"]) as d:
            pts, cuts, answer = fixture()
            self.assertEqual(d.detect_batch(pts, cuts), answer)
            self.assertEqual(d.detect_batch(pts[:0], [0,0,0]), ((),()))
            self.assertEqual(d.detect_batch(np.array([[0,0,1],[1,0,0],[0,1,0]]),
                                            [0,1,3,3]), ((),(),()))
            self.assertTrue(d._device.info()["device"])
