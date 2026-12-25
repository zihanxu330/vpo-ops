"""Run the v0.2.0 acceptance suite with an isolated Linux hipcc wrapper."""
import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arch", help="Target of visible GPU zero, e.g. gfx1100")
    parser.add_argument("--repeats", type=int, default=101)
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("Use a Linux ROCm development environment.")
    if args.output.exists() or args.repeats < 1:
        parser.error("Choose a fresh output file and a positive repeat count.")
    compiler = shutil.which("hipcc") or shutil.which("hipcc", path="/opt/rocm/bin")
    if not compiler:
        parser.error("hipcc is required.")
    folder = Path(__file__).resolve().parent
    env = dict(os.environ, VPO_REAL_HIPCC=str(Path(compiler).absolute()))
    with tempfile.TemporaryDirectory(prefix="vpo-hip-") as temp:
        shim = Path(temp).absolute() / "hipcc"
        run = shlex.join([sys.executable, "-B", str(folder / "hip_object.py")])
        shim.write_text(f'#!/bin/sh\nexec {run} "$@"\n', encoding="utf8", newline="\n")
        shim.chmod(0o700)
        cmd = [sys.executable, str(folder.parent / "accept.py"), "hip",
               "--compiler", str(shim), "--output", str(args.output),
               "--repeats", str(args.repeats)]
        if args.arch:
            cmd.extend(["--arch", args.arch])
        return subprocess.run(cmd, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
