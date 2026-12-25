"""CPU-only fixtures for raw code objects and Clang offload containers."""
import struct
import unittest

from tools.hip_object import unwrap


MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"
HOST = b"host-x86_64-unknown-linux-gnu"
TARGET = b"hipv4-amdgcn-amd-amdhsa--gfx1100"
# Synthetic ELF64 header. The device loader remains responsible for execution.
ELF = struct.pack("<16sHHIQQQIHHHHHH", b"\x7fELF\x02\x01\x01\x40\x02",
                  3, 224, 1, 0, 0, 0, 0x41, 64, 56, 0, 64, 0, 0)


def bundle(*entries):
    header = MAGIC + struct.pack("<Q", len(entries))
    data = b""
    for name, payload in entries:
        header += struct.pack("<QQQ", 4096 + len(data), len(payload), len(name)) + name
        data += payload
    return header.ljust(4096, b"\0") + data


def field(blob, offset, value):
    return blob[:offset] + struct.pack("<Q", value) + blob[offset + 8:]


class HipObjectTests(unittest.TestCase):
    def test_raw_elf_passes_through(self):
        self.assertEqual(unwrap(ELF, "gfx1100"), ELF)

    def test_zero_length_host_and_multiple_targets(self):
        blob = bundle((HOST, b""), (TARGET, ELF + b"chosen"),
                      (TARGET.replace(b"gfx1100", b"gfx942"), ELF + b"other"))
        self.assertEqual(unwrap(blob, "gfx1100"), ELF + b"chosen")
        self.assertEqual(unwrap(blob, "gfx942"), ELF + b"other")
        with self.assertRaises(ValueError):
            unwrap(blob, "gfx90a")

    def test_target_features_and_legacy_prefix(self):
        for target in (TARGET + b":xnack-", TARGET.replace(b"hipv4-", b"hip-")):
            self.assertEqual(unwrap(bundle((target, ELF)), "gfx1100"), ELF)

    def test_no_unique_architecture(self):
        for entries in (((HOST, b""),), ((TARGET + b"0", ELF),),
                        ((TARGET.replace(b"hipv4-", b"openmp-"), ELF),),
                        ((TARGET, ELF), (TARGET, ELF)),
                        ((TARGET + b":xnack-", ELF), (TARGET + b":xnack+", ELF))):
            with self.subTest(names=[name for name, _ in entries]), self.assertRaises(ValueError):
                unwrap(bundle(*entries), "gfx1100")

    def test_truncated_headers_and_tables(self):
        blob = bundle((TARGET, ELF))
        for n in (0, 1, 23, 24, 31, 32, 33, 55, 56, 56 + len(TARGET) - 1):
            with self.subTest(size=n), self.assertRaises(ValueError):
                unwrap(blob[:n], "gfx1100")
        # The first empty host record is valid. The second record lacks one byte.
        host_only = MAGIC + struct.pack("<QQQQ", 2, 0, 0, len(HOST)) + HOST
        with self.assertRaises(ValueError):
            unwrap(host_only + bytes(23), "gfx1100")

    def test_bad_offsets_counts_and_sizes(self):
        blob = bundle((TARGET, ELF))
        for offset, value in ((24, 0), (24, 65), (32, 0), (32, len(blob) + 1),
                              (32, 2**64 - 1), (40, len(ELF) + 1), (48, 2**64 - 1)):
            with self.subTest(offset=offset, value=value), self.assertRaises(ValueError):
                unwrap(field(blob, offset, value), "gfx1100")

    def test_invalid_bundled_elf(self):
        invalid = [b"", ELF[:-1], b"noop" + ELF[4:]]
        # Reject ELF32, big-endian, relocatable and x86-64 objects.
        for offset, value in ((4, 1), (5, 2), (16, 1), (18, 62)):
            invalid.append(ELF[:offset] + bytes([value]) + ELF[offset + 1:])
        for payload in invalid:
            with self.subTest(header=payload[:20]), self.assertRaises(ValueError):
                unwrap(bundle((TARGET, payload)), "gfx1100")
