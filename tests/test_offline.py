"""No AMD driver, Clang or llvmlite is needed for these parser tests."""
import copy
import unittest
from tools.check_amd import ABI, TARGETS, inspect_notes, source_hash, verify


NOTES = """Format: elf64-amdgpu
OS/ABI: AMDGPU_HSA (0x40)
Type: SharedObject (0x3)
Machine: EM_AMDGPU (0xE0)
EF_AMDGPU_MACH_AMDGCN_GFX90A (0x3F)
Symbol {
  Name: vpo_ghost (1)
  Type: Function
  Binding: Global
}
Symbol {
  Name: vpo_ghost.kd (11)
  Type: Object
  Binding: Global
}
amdhsa.kernels:
  - .agpr_count:     0
    .args:
      - .address_space: global
        .name: data.coerce
        .offset: 0
        .size: 8
        .value_kind: global_buffer
      - .name: first_target
        .offset: 8
        .size: 4
        .value_kind: by_value
      - .name: words
        .offset: 12
        .size: 4
        .value_kind: by_value
      - .name: count
        .offset: 16
        .size: 4
        .value_kind: by_value
      - .offset: 24
        .size: 4
        .value_kind: hidden_block_count_x
    .max_flat_workgroup_size: 1024
    .name: vpo_ghost
    .symbol: vpo_ghost.kd
    .wavefront_size: 64
amdhsa.target: amdgcn-amd-amdhsa-elf-gfx90a
"""


def report():
    return dict(schema=1, mode="offline-amdgpu", hipcc_tested=False, hardware_tested=False,
                source_sha256=source_hash(), clang="23.1.7", llvm="22.1.0",
                targets=[dict(arch=k, wavefront=v, max_group=1024, args=copy.deepcopy(ABI))
                         for k, v in TARGETS.items()])


class OfflineChecks(unittest.TestCase):
    def test_explicit_arguments(self):
        self.assertEqual(inspect_notes(NOTES, "gfx90a"), report()["targets"][0])

    def test_metadata_errors(self):
        for before, after in [
            ("SharedObject", "Relocatable"), ("EM_AMDGPU", "EM_X86_64"),
            ("GFX90A", "GFX942"), ("elf-gfx90a", "elf-gfx942"),
            ("Name: vpo_ghost.kd", "Name: invalid.kd"), (".size: 8", ".size: 4"),
            (".offset: 16", ".offset: 12"), (".name: words", ".name: count"),
            ("hidden_block_count_x", "by_value"), ("wavefront_size: 64", "wavefront_size: 32"),
            ("workgroup_size: 1024", "workgroup_size: 128"),
        ]:
            with self.subTest(before=before), self.assertRaises(ValueError):
                inspect_notes(NOTES.replace(before, after), "gfx90a")

    def test_report_scope_and_integrity(self):
        verify(report())
        for patch in (dict(hardware_tested=True), dict(hipcc_tested=True), dict(mode="hip"),
                      dict(source_sha256="0"*64), dict(targets=[]), dict(extra="untrusted")):
            with self.subTest(fields=list(patch)), self.assertRaises(ValueError):
                verify({**report(), **patch})
        invalid = report()
        invalid["targets"][2]["args"][0][2] = 4
        with self.assertRaises(ValueError):
            verify(invalid)
        repeated = report()
        repeated["targets"][1] = repeated["targets"][0]
        with self.assertRaises(ValueError):
            verify(repeated)


if __name__ == "__main__":
    unittest.main()
