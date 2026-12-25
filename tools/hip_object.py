from pathlib import Path
import os, struct, subprocess, sys


def unwrap(blob, arch):
    if blob.startswith(b'\x7fELF'):
        return blob
    if not blob.startswith(b'__CLANG_OFFLOAD_BUNDLE__') or len(blob) < 32:
        raise ValueError('Unknown HIP output format')
    count = struct.unpack_from('<Q', blob, 24)[0]
    if not 1 <= count <= 64:
        raise ValueError('Unexpected number of offload targets')
    pos, found = 32, []
    for _ in range(count):
        if pos + 24 > len(blob):
            raise ValueError('Truncated bundle entry')
        off, size, n = struct.unpack_from('<QQQ', blob, pos)
        pos += 24
        if n > 512 or pos+n > len(blob) or off+size > len(blob):
            raise ValueError('Invalid bundle boundary')
        name = blob[pos:pos+n].decode('ascii').split(':')[0]
        pos += n
        if name in [prefix + '-amdgcn-amd-amdhsa--' + arch for prefix in ('hip','hipv4')]:
            found.append((off, size))
    if len(found) != 1 or found[0][0] < pos:
        raise ValueError('Need exactly one matching HIP code object')
    off, size = found[0]
    elf = blob[off:off+size]
    if size < 64 or elf[:6] != b'\x7fELF\x02\x01' or elf[16:20] != b'\x03\x00\xe0\x00':
        raise ValueError('Expected a little-endian AMDGPU ELF shared object')
    return elf


def main():
    args = sys.argv[1:]
    subprocess.run([os.environ['VPO_REAL_HIPCC'], *args], check=True)
    if '--genco' in args:
        arch, = [s.split('=', 1)[1] for s in args if s.startswith('--offload-arch=')]
        out = Path(args[args.index('-o')+1])
        raw = out.read_bytes()
        obj = unwrap(raw, arch)
        if obj != raw:
            out.write_bytes(obj)


if __name__ == '__main__':
    main()
