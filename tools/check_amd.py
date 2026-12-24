"""Offline AMDGPU code generation and ABI checks. Never loads a device module."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

SOURCE = Path(__file__).resolve().parents[1] / "vpo_ops" / "kernels"
TARGETS = {"gfx90a": 64, "gfx942": 64, "gfx1100": 32}
ABI = [
    ["data", 0, 8, "global_buffer"],
    ["first_target", 8, 4, "by_value"],
    ["words", 12, 4, "by_value"],
    ["count", 16, 4, "by_value"],
]


def source_hash():
    # Match vpo_ops.build's HIP source fingerprint, independent of build flags.
    return sha256((SOURCE / "ghost.hip").read_bytes() +
                  (SOURCE / "ghost.inc").read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inspect_notes(notes, arch):
    """Parse llvm-readobj text. Treat absent or ambiguous fields as a failure."""
    def field(name):
        values = re.findall(r"(?m)^[ \t]*(?:- )?" + re.escape(name) + r":[ \t]+(\S+)", notes)
        require(len(values) == 1, "missing or duplicate " + name)
        return values[0]

    require(arch in TARGETS, "unsupported target")
    require(field("Format") == "elf64-amdgpu" and field("Machine") == "EM_AMDGPU"
            and field("OS/ABI") == "AMDGPU_HSA" and "Type: SharedObject" in notes,
            "expected shared AMDGPU HSA ELF")
    require(re.search(r"\bEF_AMDGPU_MACH_AMDGCN_" + arch.upper() + r"\b", notes)
            and field("amdhsa.target").split(":")[0].endswith("-" + arch), "target mismatch")
    require(field(".symbol") == "vpo_ghost.kd" and
            re.search(r"(?m)^ +\.name: +vpo_ghost *$", notes), "wrong kernel")
    for symbol, kind in [("vpo_ghost", "Function"), ("vpo_ghost.kd", "Object")]:
        entry = re.search(r"Symbol \{\s*Name: " + re.escape(symbol) + r"\s[^}]*\}", notes)
        require(entry and "Type: " + kind in entry[0] and "Binding: Global" in entry[0]
                and "Section: Undefined" not in entry[0], "missing exported " + symbol)

    parts = notes.split(".args:")
    require(len(parts) == 2, "expected one argument section")
    rows = re.split(r"(?m)^      - ", parts[1].split("\n    .", 1)[0])[1:]
    args = []
    for row in rows:
        attrs = dict(re.findall(r"\.(\w+):\s+(\S+)", row))
        kind = attrs.get("value_kind", "")
        if kind.startswith("hidden_"):
            continue
        name = attrs.get("name", "").removesuffix(".coerce")
        if kind == "global_buffer":
            require(attrs.get("address_space") == "global", "wrong address space")
        args.append([name, int(attrs.get("offset", -1)), int(attrs.get("size", -1)), kind])
    require(args == ABI, "explicit kernel argument mismatch")
    wave = int(field(".wavefront_size"))
    group = int(field(".max_flat_workgroup_size"))
    require(wave == TARGETS[arch], "unexpected wavefront width")
    require(group >= 256, "offline kernel needs 256 threads")
    return dict(arch=arch, wavefront=wave, max_group=group, args=args)


def which(name):
    choices = [os.environ.get("VPO_LLVM_BIN"), os.environ.get("PATH")]
    if os.name == "nt" and "ProgramFiles" in os.environ:
        choices.append(str(Path(os.environ["ProgramFiles"]) / "LLVM" / "bin"))
    for directory in filter(None, choices):
        found = shutil.which(name, path=directory)
        if found:
            return str(Path(found).absolute())
    raise RuntimeError("Missing " + name + ". Set VPO_LLVM_BIN to an LLVM bin directory.")


def compile_target(arch, llvm, compiler, linker, reader):
    # No output ever enters VPO_OPS_DIR or the installed Python package.
    with tempfile.TemporaryDirectory(prefix="vpo-offline-") as work:
        ir, obj, elf = [Path(work) / ("probe." + suffix) for suffix in ("ll", "o", "elf")]
        subprocess.run([compiler, "-cc1", "-triple", "amdgcn-amd-amdhsa", "-target-cpu",
                        arch, "-x", "hip", "-fcuda-is-device", "-DVPO_OFFLINE", "-std=c++17",
                        "-O2", "-emit-llvm", "ghost.hip", "-o", str(ir)], cwd=SOURCE, check=True)
        text = ir.read_text(encoding="utf-8")
        # Clang 23 emits optimization attributes unavailable in LLVM 22.
        if llvm.llvm_version_info[0] == 22:
            text = text.replace(", target_mem: none", "").replace("nocreateundeforpoison ", "")
        module = llvm.parse_assembly(text)
        module.verify()
        machine = llvm.Target.from_triple(module.triple).create_target_machine(cpu=arch)
        obj.write_bytes(machine.emit_object(module))
        subprocess.run([linker, "-shared", "--no-undefined", str(obj), "-o", str(elf)], check=True)
        notes = subprocess.check_output([reader, "--file-headers", "--notes", "--dyn-symbols",
                                         str(elf)], text=True, errors="replace")
        return inspect_notes(notes, arch)


def generate():
    import llvmlite.binding as llvm
    llvm.initialize_all_targets()
    llvm.initialize_all_asmprinters()
    compiler, linker, reader = map(which, ("clang++", "ld.lld", "llvm-readobj"))
    version = subprocess.check_output([compiler, "--version"], text=True)
    clang = re.search(r"clang version (\d+\.\d+\.\d+)", version)
    require(clang, "cannot identify Clang version")
    report = dict(schema=1, mode="offline-amdgpu", hipcc_tested=False, hardware_tested=False,
                  source_sha256=source_hash(), clang=clang[1],
                  llvm=".".join(map(str, llvm.llvm_version_info)), targets=[])
    for arch in TARGETS:
        report["targets"].append(compile_target(arch, llvm, compiler, linker, reader))
    return report


def verify(report):
    """Validate the record against local sources without rerunning code generation."""
    require(isinstance(report, dict) and set(report) == {
        "schema", "mode", "hipcc_tested", "hardware_tested", "source_sha256",
        "clang", "llvm", "targets"}, "unexpected report fields")
    require(type(report["schema"]) is int and report["schema"] == 1 and
            report["mode"] == "offline-amdgpu" and report["hipcc_tested"] is False
            and report["hardware_tested"] is False, "invalid offline scope")
    require(report["source_sha256"] == source_hash(), "kernel source changed")
    for key in ("clang", "llvm"):
        require(isinstance(report[key], str) and re.fullmatch(r"\d+\.\d+\.\d+", report[key]),
                "invalid version field")
    rows = report["targets"]
    require(isinstance(rows, list) and len(rows) == len(TARGETS), "incomplete target set")
    for row, arch in zip(rows, TARGETS):
        require(isinstance(row, dict) and set(row) == {"arch", "wavefront", "max_group", "args"}
                and row["arch"] == arch and row["wavefront"] == TARGETS[arch]
                and type(row["max_group"]) is int and row["max_group"] >= 256
                and json.dumps(row["args"]) == json.dumps(ABI), "invalid row for " + arch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path, help="generate a new offline JSON report")
    group.add_argument("--verify", type=Path, help="check report structure and source hash only")
    args = parser.parse_args()
    if args.verify is not None:
        verify(json.loads(args.verify.read_text(encoding="utf-8")))
        print("Offline report matches source and schema. No device test.")
        return
    if args.output.suffix.lower() != ".json" or args.output.exists():
        parser.error("choose a fresh .json output path")
    report = generate()
    verify(report)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print("Offline AMDGPU checks passed for", ", ".join(TARGETS))
    print("hipcc and hardware remain untested.")


if __name__ == "__main__":
    main()
