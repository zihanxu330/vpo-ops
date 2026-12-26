# Changelog

## Benchmark tools · 2026-12-26

- Added a [depth sweep](docs/depth-sweep.md) to check coordinate and exposure identity across three depth layouts and two batch sizes. It reports packed sizes on the CPU and offers optional HIP and CUDA timing.
- Extended the offline verifier to show wall-time percentiles, the same-device median ratio and separate diagnostic intervals. The verifier now rejects malformed samples and counts, including JSON booleans in numeric fields.
- Added regression tests for the published HIP and CUDA tables. Both original records, the detector API and the kernels are unchanged.

## Radeon validation · 2026-12-25

- Added a [gfx1100 acceptance record](docs/radeon.md), an offline report test and a Linux launcher for hipcc offload bundles. The detector API and kernels remain at 0.2.0.
- Added a three-target example that removes a false hit by changing one exposure boundary.

## 0.2.0

- Added independent batched exposures with a single GPU kernel launch for a nonempty batch.
- Added 131-exposure projection tests, warm wall timings, separate stage diagnostics and portable acceptance reports.
- Added an offline AMDGPU code generation check for three targets and an independent CPU workflow for GitHub Actions.
- Retained the 0.1.0 detector API. Device code is identical across these releases. Explicit GPU requests still fail if no matching module or hardware is present.

## 0.1.0

- Introduced CPU, CUDA and HIP implementations, seeded checks, a single-exposure benchmark and a bilingual offline demo.
