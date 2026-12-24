"""Tests of the binding's launch arguments and error paths without a HIP device."""
import ctypes as ct
import unittest
from unittest.mock import patch
import numpy as np

from accept import hip_arch
from vpo_ops import Detector
from vpo_ops._device import Device


class HipBinding(unittest.TestCase):
    def test_detect_arch(self):
        self.assertEqual(hip_arch("  Name: gfx942\n Name: gfx942\n"), "gfx942")
        for info in ("", "Name: gfx1100\nName: gfx942"):
            with self.assertRaises(ValueError):
                hip_arch(info)

    def test_arguments_and_cleanup(self):
        events = []
        memory = []
        uploads = []
        def fake(name, signature, *args):
            events.append(name)
            if name == "hipGetDevice":
                args[0]._obj.value = 0
            if name == "hipMalloc":
                memory.append(ct.create_string_buffer(args[1]))
                args[0]._obj.value = ct.addressof(memory[-1])
            elif name == "hipMemcpy":
                dst, src, size, direction = args
                self.assertEqual(direction, 1 if isinstance(dst, ct.c_void_p) else 2)
                if direction == 1:
                    uploads.append(size)
                ct.memmove(dst, src, size)
            elif name == "hipModuleGetFunction":
                self.assertEqual(args[2], b"vpo_ghost")
            elif name == "hipModuleLaunchKernel":
                self.assertEqual(args[1:7], (1,1,1,256,1,1))
                argv = args[-2]
                address = ct.c_void_p.from_address(argv[0]).value
                self.assertEqual(address, ct.addressof(memory[-1]))
                start, width, count = [ct.c_uint.from_address(argv[i]).value for i in (1,2,3)]
                data = np.frombuffer(memory[-1], dtype=np.uint32)
                self.assertGreaterEqual(len(data), start + count)
                self.assertEqual(uploads[-1], 4 * (start + count))
                for i in range(count):
                    row, w = divmod(i, width)
                    data[start+i] = data[data[2*row]+w] & data[data[2*row+1]+w] & ~data[start+i]
        with patch("vpo_ops._device.read_module", return_value=b"fixture"), \
             patch("vpo_ops._device._library"), patch.object(Device, "_call", side_effect=fake):
            with Detector("hip") as d:
                self.assertEqual(d.detect([(0,1,0),(0,0,1),(1,0,0)]), ((0,0,0),))
                self.assertEqual(d.detect([(0,1,0)]), ())
        self.assertEqual(events.count("hipModuleLaunchKernel"), 2)
        self.assertEqual(events.count("hipMalloc"), 1)
        self.assertEqual(events[-3:], ["hipFree", "hipModuleUnload", "hipSetDevice"])

    def test_no_fallback_on_load_failure(self):
        events = []
        def fake(name, *_):
            events.append(name)
            if name == "hipModuleGetFunction":
                raise RuntimeError("missing symbol")
        with patch("vpo_ops._device.read_module", return_value=b"fixture"), \
             patch("vpo_ops._device._library"), patch.object(Device, "_call", side_effect=fake):
            with self.assertRaisesRegex(RuntimeError, "missing symbol"):
                with Detector("hip"):
                    self.fail("unreachable")
        self.assertEqual(events[-2:], ["hipModuleUnload", "hipSetDevice"])
