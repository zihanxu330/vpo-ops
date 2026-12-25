# CUDA acceptance record

Release 0.2.0. The [raw JSON](cuda-sm89.json) contains all measurements and module fingerprints. The benchmark uses generated integer lattices. It does not read user data.

## Reproduce

Use Python 3.10 or newer, NumPy, a supported NVIDIA driver and a Clang build with the NVPTX target. The recorded system used Windows, Python 3.11.9, NumPy 2.4.6, an NVIDIA GeForce RTX 4060 Laptop GPU and Clang 23.1.7. Adjust the architecture for your GPU.

```sh
python -m pip install .
python accept.py cuda --arch sm_89 --repeats 101 --output local.json
python -m tools.report cuda local.json
```

Auto-discovery prefers nvcc. If both compilers are installed, pass `--compiler` with the absolute path to clang++ to reproduce the tested build. The runner compiles a device-only PTX module, checks the actual device and fails on a result mismatch. The published run passed 23 unit tests and 65 seeded checks against the CPU. The bundled report can be checked without a GPU.

```sh
python -m tools.report cuda docs/cuda-sm89.json
```

## What the numbers mean

The same 100,000 targets are split into 131 exposures. Each exposure is a translated 8 × 8 × 12 block missing four or five diagonal points. All three lines through each missing position remain supported. Both paths returned exactly 608 expected ghosts, including their exposure identities. Both use a warm detector and include host packing, transfers, computation and result decoding. Sample generation, module creation, sorting into exposures and verifying results fall outside the timed region.

| RTX 4060 Laptop GPU | Median | P99 | Maximum |
|---|---:|---:|---:|
| 131 separate calls | 21.031 ms | 37.380 ms | 37.397 ms |
| One batched call | 7.399 ms | 9.513 ms | 10.017 ms |

The runner performs three warmups then 101 samples per path, measuring the batch first. The ratio of the medians was 2.84× on this run. Frequency, power and other system activity were uncontrolled. This comparison describes one synthetic workload and cannot establish a sustained display frame rate. Device event diagnostics run separately.

Use `profile.separate` and `profile.batch` to reproduce the table. The top-level `median_ms` of 26.8494 ms belongs to a separate test with a single dense exposure and one expected ghost. It is excluded from the ratio.

## Hardware coverage

| Backend | Evidence |
|---|---|
| CPU | Reference implementation, exhaustive 2 × 2 × 2 inputs, random tests and batch checks |
| CUDA | Windows and Clang PTX on the device above |
| HIP / ROCm | [Linux gfx1100 acceptance](radeon.md) with hipcc and [offline checks](amd-offline.md) on gfx90a, gfx942 and gfx1100 |

A JSON consistency check validates recorded fields and summary calculations. It cannot authenticate a device or replace a fresh run.
