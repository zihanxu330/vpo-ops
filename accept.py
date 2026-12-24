"""Build and validate the selected backend on a real local GPU. Does not upload data."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from vpo_ops.build import build
from vpo_ops.verify import verify
from vpo_ops.profile import profile
from tools.report import validate


def hip_arch(info):
    choices = set(re.findall(r"(?m)^\s*Name:\s+(gfx[0-9][0-9a-f]{2,3})\b", info))
    if len(choices) != 1:
        raise ValueError("Use --arch with the target of visible GPU 0 from rocminfo")
    return choices.pop()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("backend", choices=["cuda", "hip"])
    ap.add_argument("--arch")
    ap.add_argument("--compiler")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--repeats", type=int, default=31)
    args = ap.parse_args()
    if args.output.exists():
        ap.error("select a fresh report path")
    if args.backend == "hip" and not args.arch:
        rocminfo = shutil.which("rocminfo") or shutil.which("rocminfo", path="/opt/rocm/bin")
        if not rocminfo:
            ap.error("rocminfo missing. Use a ROCm development image with hipcc and rocminfo")
        info = subprocess.check_output([rocminfo], text=True, errors="replace", timeout=45)
        args.arch = hip_arch(info)
    if not args.arch:
        ap.error("specify --arch for CUDA")
    if args.repeats < 1:
        ap.error("--repeats must be positive")
    if os.environ.get("VPO_OPS_DIR"):
        os.environ["VPO_OPS_DIR"] = str(Path(os.environ["VPO_OPS_DIR"]).expanduser().resolve())
    module = build(args.backend, args.arch, args.compiler)
    root = Path(__file__).resolve().parent
    env = dict(os.environ, VPO_TEST_BACKEND=args.backend)
    subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
                   cwd=root, check=True, env=env)
    report = verify(args.backend, args.repeats)
    if report["module"] != module:
        raise RuntimeError("module changed during validation")
    report["device_tests"] = "passed"
    report["mode"] = "device-acceptance"
    report["profile"] = profile(args.backend, args.repeats)
    validate(json.loads(json.dumps(report, allow_nan=False)), args.backend)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
    p = report["profile"]
    print(f'{args.backend} checks passed on {p["runtime"]["device"]}.')
    print(f'Single {report["median_ms"]:.3f} ms, 131 batched {p["batch"]["median_ms"]:.3f} ms.')
    print(f'Report: {args.output}')


if __name__ == "__main__":
    main()
