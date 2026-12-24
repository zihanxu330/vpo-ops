"""Compile a single device module for the requesting machine."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

KERNELS = Path(__file__).resolve().parent / "kernels"


def module_file(backend):
    default = KERNELS.parent / "_modules"
    folder = Path(os.environ.get("VPO_OPS_DIR") or default).expanduser().resolve()
    return folder / ("ghost.ptx" if backend == "cuda" else "ghost.hsaco")


def _source_hash(backend):
    ext = "cu" if backend == "cuda" else "hip"
    return sha256((KERNELS / ("ghost." + ext)).read_bytes() +
                  (KERNELS / "ghost.inc").read_bytes()).hexdigest()


def read_module(backend):
    path = module_file(backend)
    try:
        image = path.read_bytes()
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    except FileNotFoundError as err:
        raise RuntimeError(f"Missing {backend} module. Run python -m vpo_ops.build "
                           f"{backend} --arch YOUR_ARCH first") from err
    if (meta["backend"] != backend or meta["source"] != _source_hash(backend)
            or meta["binary"] != sha256(image).hexdigest()):
        raise RuntimeError("Stale device module or manifest. Rebuild for this checkout.")
    return image


def command(backend, arch, compiler, out):
    exe = Path(compiler).stem.lower()
    if backend == "cuda":
        if not re.fullmatch(r"sm_[0-9]{2,3}[af]?", arch):
            raise ValueError("expected sm_XX")
        if exe == "nvcc":
            flags = ["--ptx", "-arch=" + arch]
        elif exe.startswith("clang"):
            flags = ["-x", "cuda", "--cuda-device-only", "-nocudainc",
                     "-nocudalib", "--cuda-gpu-arch=" + arch, "-S"]
        else:
            raise ValueError("CUDA compiler must be nvcc or clang++")
        src = "ghost.cu"
    elif backend == "hip":
        if not re.fullmatch(r"gfx[0-9][0-9a-f]{2,3}", arch):
            raise ValueError("expected a gfx target from rocminfo")
        flags = ["--genco", "--offload-arch=" + arch]
        src = "ghost.hip"
    else:
        raise ValueError(backend)
    return [compiler, *flags, "-std=c++17", "-O3", src, "-o", str(out)]


def build(backend, arch, compiler=None):
    out = module_file(backend)
    if not compiler:
        if backend == "cuda":
            compiler = shutil.which("nvcc") or shutil.which("clang++")
            standard = Path(r"C:\Program Files\LLVM\bin\clang++.exe")
            if not compiler and standard.is_file():
                compiler = str(standard)
        else:
            compiler = shutil.which("hipcc") or shutil.which("hipcc", path="/opt/rocm/bin")
    if not compiler:
        raise RuntimeError("Install nvcc or Clang for CUDA, hipcc for ROCm")
    env = os.environ.copy()
    if backend == "hip":
        env["HIP_PLATFORM"] = "amd"
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        tmp = Path(folder) / out.name
        cmd = command(backend, arch, compiler, tmp)
        subprocess.run(cmd, cwd=KERNELS, env=env, check=True)
        data = tmp.read_bytes()
        if backend == "cuda":
            if not re.search(rb"\.entry\s+vpo_ghost\b", data):
                raise RuntimeError("PTX missing vpo_ghost")
        elif data[:4] != b"\x7fELF" or data[18:20] != b"\xe0\x00" or b"vpo_ghost" not in data:
            raise RuntimeError("Expected AMDGPU ELF with vpo_ghost")
        meta = dict(backend=backend, arch=arch, compiler=Path(compiler).name,
                    binary=sha256(data).hexdigest(), source=_source_hash(backend))
        record = tmp.with_suffix(".json")
        record.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        tmp.replace(out)
        record.replace(out.with_suffix(".json"))
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["cuda", "hip"])
    parser.add_argument("--arch", required=True)
    parser.add_argument("--compiler", help="compiler name or absolute path")
    args = parser.parse_args()
    print(json.dumps(build(args.backend, args.arch, args.compiler), indent=2))


if __name__ == "__main__":
    main()
