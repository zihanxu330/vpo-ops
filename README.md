# VPO · Volumetric Projection Operators

[简体中文](README.zh-CN.md) · **0.2.0** · Python 3.10+ · NumPy 1.24+

Detect ghost voxels in one exposure or a batch of independent exposures. Each target lights three orthogonal lines identified by its XY, XZ and YZ coordinates. A ghost is a position outside the target set supported by all three projections in the same exposure. This discrete model excludes beam width and scattering.

**CUDA tested on Windows with an RTX 4060 Laptop GPU and Clang NVPTX.** HIP / ROCm is experimental. [AMD offline checks](docs/amd-offline.md) are available. Compilation with hipcc and execution on an AMD GPU are pending.

![Three targets supply the projection lines that create a ghost at the origin.](docs/ghost.svg)

On a synthetic test with 100,000 targets across 131 exposures, batching reduced median detection time from **21.031 ms to 7.399 ms**. Both paths found all 608 expected ghosts. These timings cover detection only. See the [test setup and limits](docs/validation.md) and [raw CUDA samples](docs/cuda-sm89.json).

## Try it on a CPU

From the directory containing `pyproject.toml`, run the following commands.

```sh
python -m pip install .
python -m unittest discover -s tests -v
python -m examples.demo --backend cpu --output demo.html
```

Open the generated file locally. Rotate the three targets, hide a supporting point, or fill the ghost. Four examples use detector output embedded at generation time. The viewer works offline. The Python package contains the operator and its device sources. The demo, tests and acceptance runner are in this source distribution.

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
| AMD HIP (experimental) | Linux ROCm development installation with hipcc and rocminfo | `python accept.py hip --output hip.json` |

Replace `sm_89` with the target of your device. For HIP use `--arch gfx942` only if GPU 0 matches that target. For an explicit compiler pass `--compiler` and its absolute path. HIP can also use `VPO_HIP_LIBRARY` to locate the runtime.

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

Check a local report with `python -m tools.report cuda cuda.json` or `python -m tools.report hip hip.json`. To check the included CUDA report without a GPU, run `python -m tools.report cuda docs/cuda-sm89.json`. These commands verify fields, the kernel source fingerprint and timing summaries. Keep the original hardware log as provenance.

## Semantics and limits

- Each call takes an iterable of integer triples or an integer array of shape `(N, 3)`. Negative coordinates and duplicates are supported. Duplicates collapse to a single target. The result is a lexicographically sorted tuple of unique coordinates. Booleans and floats are rejected.
- The CPU uses a set join. Both device backends share a 32-bit mask intersection kernel. Use NumPy inputs for vectorized host packing. The host compresses coordinates, transfers masks and decodes the result. The module and device buffer are reused inside a detector context.
- An oversized packed GPU buffer (over 256 MiB) or more than 2 million output coordinates raises `MemoryError`. Host temporaries need additional memory. Keep exposure boundaries intact when batching.
- `python -m vpo_ops.verify --backend cpu --repeats 11` times a dense 50 × 50 × 40 block with the origin replaced by one isolated point. It reports wall time per warmed detection including host preparation, GPU transfers where applicable and decoding. It excludes data generation and device setup. This synthetic example says nothing about full display frame rate.

## Validation status

Windows, RTX 4060 Laptop GPU, Clang NVPTX and CPU have been exercised. AMD offline code generation was checked for gfx90a, gfx942 and gfx1100. **HIP hardware execution and hipcc compilation remain unverified.** Offline checks use a separate device-only branch. Binding tests use simulated calls and do not certify hardware. Linux CUDA, NVCC and Windows HIP also need independent validation.

## License

MIT applies to the code in this package. Install third-party compilers, drivers, runtimes and NumPy separately. See [LICENSE](LICENSE).
