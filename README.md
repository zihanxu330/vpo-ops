# VPO · Volumetric Projection Operators

[![Portable operator tests](https://github.com/zihanxu330/vpo-ops/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/zihanxu330/vpo-ops/actions/workflows/tests.yml)

[简体中文](README.zh-CN.md) · Python 3.10+ · NumPy 1.24+ · [MIT](LICENSE)

Detect unintended voxels in a single exposure or a batch of independent exposures using a CPU, AMD HIP or NVIDIA CUDA. Three targets can light a fourth point when their XY, XZ and YZ projections intersect. VPO returns those extra points, grouped by exposure.

![Three targets supply the projection lines that create a ghost at the origin.](docs/ghost.svg)

## How much does batching save?

On AMD Radeon Cloud (device reports `gfx1100`; exact retail model not identified), batching 131 exposures cut median detection time from **21.445 ms to 4.490 ms** (4.78× speedup). Both paths found all 608 expected ghosts in the correct exposures among 100,000 synthetic targets.

| Recorded run | P50, 131 calls → 1 batch | P99, 131 calls → 1 batch | Median ratio | Raw samples |
|---|---:|---:|---:|---|
| [AMD Radeon Cloud (gfx1100) · HIP (experimental) · Linux](docs/radeon.md) | 21.445 → 4.490 ms | 21.824 → 5.017 ms | **4.78×** | [gfx1100](docs/hip-gfx1100.json) |
| [RTX 4060 Laptop · CUDA · Windows](docs/validation.md) | 21.031 → 7.399 ms | 37.380 → 9.513 ms | **2.84×** | [sm_89](docs/cuda-sm89.json) |

Compare **within each row**. Each run used 101 samples per path on one GPU. The machines, operating systems and compilers differed. Times include host packing, transfers, GPU work and decoding. Scheduling, display commands and physical output are outside the measurement.

**Reproducing the results?** Check out the [validation snapshot `rocm-validation-2026-12-26`](https://github.com/zihanxu330/vpo-ops/tree/rocm-validation-2026-12-26) at [commit `26458e0`](https://github.com/zihanxu330/vpo-ops/commit/26458e02b90344e15406479e9e9f8c1e465058dc), which includes the recorded raw measurements and offline verification tools. From a fresh clone, run `git checkout 26458e02b90344e15406479e9e9f8c1e465058dc` before the commands below. The [validation release](https://github.com/zihanxu330/vpo-ops/releases/tag/rocm-validation-2026-12-26) includes source archives and reproduction notes. The detector API and kernels remain **0.2.0**; the [original tag](https://github.com/zihanxu330/vpo-ops/tree/v0.2.0) predates Radeon testing. `main` is the development branch. [Changes](CHANGELOG.md)

## Try it on a CPU

Run from the repository root. The example moves one target into a different exposure. Check that the ghost at `(121, -282, 120)` disappears without changing any target coordinates.

```sh
python -m pip install .
python -m examples.exposure --backend cpu
python -m examples.demo --backend cpu --output demo.html
```

Open `demo.html` locally to rotate and zoom four scenes. The viewer uses precomputed detector output and works offline. The source checkout includes the examples, tests and tools. The installed Python package contains the operator and device sources.

### Verify the measurements without a GPU

```sh
python -m tools.report hip docs/hip-gfx1100.json
python -m tools.report cuda docs/cuda-sm89.json
python -m examples.depth_sweep
python -m unittest discover -s tests -v
```

The reports check the input and kernel fingerprints, recompute timing summaries and print separate stage diagnostics. The [depth sweep](docs/depth-sweep.md) shows how the same number of targets can require very different buffer sizes.

## Python API

```python
from vpo_ops import detect_ghosts
points = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
print(detect_ghosts(points))                 # ((0, 0, 0),)
print(detect_ghosts(points + [(0, 0, 0)]))  # ()
```

## GPU quick start

Use one visible GPU per process, a 64-bit little-endian host and a matching driver. Run the acceptance command in a writable source checkout. It builds locally, runs the tests with the requested device enabled, compares 65 seeded small inputs to the CPU and checks two synthetic 100,000-point examples. Choose a fresh output filename for each run. A missing device or a mismatch stops the run. No automatic CPU fallback is used.

| Backend | Prerequisites | Build, test and benchmark |
|---|---|---|
| NVIDIA CUDA | NVIDIA driver and nvcc or Clang with NVPTX | `python accept.py cuda --arch sm_89 --repeats 101 --output cuda.json` |
| AMD HIP (experimental) | Linux ROCm development installation with hipcc and rocminfo | `python -m tools.radeon --repeats 101 --output hip.json` |

Adjust the architecture to match device zero. For a compiler that returns raw AMDGPU ELF, you can also run `python accept.py hip --output hip.json`. Only `accept.py` takes `--compiler` and its absolute path. HIP can use `VPO_HIP_LIBRARY` to locate the runtime.

To build only, use `python -m vpo_ops.build cuda --arch sm_89` or `python -m vpo_ops.build hip --arch gfx942`. Modules are local to the imported package under `vpo_ops/_modules`. For installed packages set `VPO_OPS_DIR` to the same trusted, writable absolute path during build and use. Rebuild whenever source or architecture changes. Use one detector per thread, close it on the same thread, and keep device 0 active during its lifetime.

```python
import numpy as np
from vpo_ops import Detector
points = np.array([[1,0,0], [0,1,0], [0,0,1]], dtype=np.int32)
with Detector("cuda") as op:  # "hip" selects the experimental AMD backend
    print(op.detect(points))
```

## Batch isolated exposures

Pass a single integer matrix and boundaries including zero and the final row count. In this example, the three targets would create a ghost at the origin if exposed together. The first two targets belong to one exposure and the last belongs to another, so neither group has a ghost.

```python
from vpo_ops import Detector
points = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
with Detector("cpu") as op:
    assert op.detect_batch(points, [0, 2, 3]) == ((), ())
    assert op.detect_batch(points, [0, 3]) == (((0, 0, 0),),)
```

Both GPU backends prefix the two transverse axes with the exposure index before a single launch. Equal adjacent offsets retain empty exposures. A shared Z dictionary can increase memory use when exposures have disjoint depth ranges. Split large batches at group boundaries as needed.

Run `python -m vpo_ops.profile --backend cuda --repeats 101 --output timing.json` after building. The synthetic batch has 100,000 targets across 131 exposures with 608 known ghosts. Three warmups precede each timed path. Each reported sample covers the operator call with host packing, transfers, device work and decoding. Comparisons happen outside the timed interval. The separate path uses 131 sequential calls on the same GPU and the same inputs. Diagnostic passes record host packing, copy calls, a synchronized device event interval and decoding. Those passes add synchronization overhead. Their percentiles are independent. The count above 16.67 ms is a detection-only measure.

Use `python -m tools.report hip hip.json` or `python -m tools.report cuda cuda.json` to check a new acceptance report. Keep the original hardware log as provenance.

## Semantics and limits

- A ghost lies outside the target set and has support from all three projections within the same exposure. The discrete model excludes beam width and scattering.
- Each call takes an iterable of integer triples or an integer array of shape `(N, 3)`. Negative coordinates and duplicates are supported. Duplicates collapse to a single target. The result is a lexicographically sorted tuple of unique coordinates. Booleans and floats are rejected.
- The CPU uses a set join. Both device backends share a 32-bit mask intersection kernel. Use NumPy inputs for vectorized host packing. The host compresses coordinates, transfers masks and decodes the result. The module and device buffer are reused inside a detector context.
- An oversized packed GPU buffer (over 256 MiB) or more than 2 million output coordinates raises `MemoryError`. Host temporaries need additional memory. Keep exposure boundaries intact when batching.
- `python -m vpo_ops.verify --backend cpu --repeats 11` times a dense 50 × 50 × 40 block with the origin replaced by one isolated point. It reports wall time per warmed detection including host preparation, GPU transfers where applicable and decoding. It excludes data generation and device setup. This synthetic example says nothing about full display frame rate.

## Validation status

We tested HIP on Linux gfx1100 with hipcc and CUDA on Windows with an RTX 4060 Laptop GPU and Clang NVPTX. See the [Radeon test procedure](docs/radeon.md) for the compiler adapter. The [offline checks](docs/amd-offline.md) for gfx90a, gfx942 and gfx1100 use a separate device-only branch. Linux CUDA, NVCC and Windows HIP still need independent validation.

## License

MIT applies to the code in this package. Install third-party compilers, drivers, runtimes and NumPy separately. See [LICENSE](LICENSE).
