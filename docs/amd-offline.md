# AMD offline checks

For a physical device run, see [Radeon Cloud validation](radeon.md). The checks below cover compilation only.

Use the source checkout to check AMDGPU code generation before reserving a GPU. This optional tool executes no GPU work and does not call hipcc. The offline branch uses AMD built-ins with a fixed block size of 256. It includes the same mask-intersection source as the normal HIP build.

## Generate a fresh record

Run from the repository root. The tested toolchain uses Python 3.11, Clang and LLD 23.1.7, llvm-readobj 23.1.7 and llvmlite 0.50.0 with LLVM 22.1.0. Install llvmlite in a separate development environment with the AMDGPU target enabled. Put clang++, ld.lld and llvm-readobj on PATH or set `VPO_LLVM_BIN` to the directory containing them. The default Windows LLVM installation directory is also checked.

```sh
python -m tools.check_amd --output amd-offline.json
python -m tools.check_amd --verify amd-offline.json
```

The first command builds three targets in isolated temporary directories. The files are removed when each check completes. Only a new JSON file is written at the requested destination. The script rejects an existing output path. It never installs an ELF in the runtime module directory.

| Target | Expected wavefront | Required workgroup capacity |
|---|---:|---:|
| gfx90a | 64 | ≥ 256 |
| gfx942 | 64 | ≥ 256 |
| gfx1100 | 32 | ≥ 256 |

Clang emits LLVM IR. For LLVM 22 the tool strips two unsupported optimization attributes emitted by Clang 23 before IR verification and object generation. LLD links the device object. The text parser checks AMDGPU HSA ELF metadata, target flags, kernel and descriptor exports, wavefront width and the four explicit arguments. Their offsets are 0, 8, 12 and 16 bytes, with one 64-bit global buffer address followed by three 32-bit values. Other LLVM releases may format metadata differently and cause a check to fail.

## Interpret the result

The second command checks report structure, expected target records, the recorded scope and the SHA-256 of the two local HIP sources. It requires only Python's standard library. It cannot establish who produced a report or whether the compiler ran. Regenerate the report to check code generation independently. Validate the regular HIP branch on real hardware using the acceptance steps in the main README.

## 中文速查

在源码根目录运行上面的两条命令。第一条命令离线编译三个架构，核对设备文件格式、目标架构、入口符号、四个参数的偏移和大小，以及波宽和工作组容量。临时设备文件会自动清理，工具只保留 JSON。第二条命令只用 Python 标准库复核报告结构与本地源码摘要。另见 [gfx1100 真机记录](radeon.md)。
