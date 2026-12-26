# Radeon Cloud validation of the HIP detector

[English README](../README.md) · [中文说明](../README.zh-CN.md) · [Raw samples](hip-gfx1100.json) · [CPU-only compiler checks](amd-offline.md)

## What changed when we batched 131 exposures?

We ran the v0.2.0 detector on one AMD Radeon Graphics device reporting **gfx1100**. The input consists of 100,000 targets in 131 independent exposures. Each exposure has four or five missing diagonal points inside a translated 8 × 8 × 12 block. The remaining targets still supply three intersecting beams at every missing position. Both paths returned all **608 expected ghosts** in the correct slots.

| Same Radeon GPU, 101 samples per path | P50 | P95 | P99 | Max | Over 1/60 s |
|---|---:|---:|---:|---:|---:|
| 131 sequential detections per sample | 21.445 ms | 21.671 ms | 21.824 ms | 21.827 ms | 101 |
| One batched detection per sample | 4.490 ms | 4.568 ms | 5.017 ms | 5.038 ms | 0 |

The ratio of the two medians is **4.78×**. Batching includes the exposure index in the projection keys. Lines from different exposures cannot combine. Each sample includes host packing, transfers, GPU work, synchronization and result decoding. We ran three warmups, measured the batch first and then the sequential path. The top-level 3.804 ms median in the JSON covers a different single-exposure fixture with one expected ghost.

These measurements cover one synthetic detection workload. Scheduling, generating scan commands and physical projection are outside the timer. Only compare paths within a run. The separate CUDA record uses a different machine, OS and compiler.

## Where does the batched call spend time?

The same [record](hip-gfx1100.json) includes 15 additional instrumented calls under `profile.diagnostics`. Host packing was the longest measured stage on this input. For this workload, profile coordinate compression and mask construction before tuning the intersection kernel.

| Batched stage | Median (µs) | Clock |
|---|---:|---|
| Validate input and pack masks | 3,621.345 | Host |
| Upload call | 210.770 | Host |
| Kernel event interval | 13.480 | Device |
| Readback call | 24.450 | Host |
| Decode ghost coordinates | 576.257 | Host |

The [binding](../vpo_ops/_device.py) waits for the end event before timing readback. This changes synchronization compared with the 101 wall-time samples above. Adding the five medians or dividing one by the 4.490 ms wall-time median would mix separate measurements. The event interval alone also cannot explain why batching helped, since the diagnostic pass measured only the batched path.

Try the [depth sweep](depth-sweep.md) to vary how much data the host packs while holding the target and ghost counts fixed.

## Check the saved result without a GPU

Run from the repository root with Python 3.10+ and NumPy installed.

```bash
python -m tools.report hip docs/hip-gfx1100.json
python -m examples.exposure --backend cpu
```

The first command checks the kernel fingerprint, input digest, correctness fields and sample statistics. The second isolates a false hit at `(121, -282, 120)`. Change one exposure boundary and the false hit disappears while all three coordinates stay fixed. The example uses an explicit boundary change. It does not implement a planner.

## Repeat on Radeon

Use one visible GPU, a writable checkout and a Linux ROCm development environment with hipcc, rocminfo and a temporary directory that permits execution. Choose a fresh report filename.

```bash
python -m pip install .
python -m tools.radeon --arch gfx1100 --repeats 101 --output local-hip.json
python -m tools.report hip local-hip.json
python -m examples.exposure --backend hip
```

Replace the architecture if needed. The recorded system used Linux, hipcc 7.2.53211, HIP runtime value 70253211, Python 3.12.3 and NumPy 2.5.5 on AMD Radeon Cloud. The runtime did not identify a retail board. This is the only AMD target exercised on hardware in this record.

The cloud compiler produced a Clang offload bundle. The original run used a temporary compiler adapter to extract the matching AMDGPU ELF. The included launcher automates this step, leaves the system compiler untouched and adds a check for truncated table entries. A raw ELF passes through. The recorded data predates the packaged launcher. No kernel changes were required.

## 中文速查

同一张 Radeon 上，将 131 次独立检测合为一次批处理后，耗时中位数从 21.445 ms 降至 4.490 ms，两种路径均检出 608 个预设误亮点。表中的 4.78 倍来自同卡两种调用方式的中位数之比。这里只测检测算子，未计入调度、指令生成和光学成像。独立采集的 15 次分段诊断中，主机打包中位耗时为 3.621 ms，设备内核事件区间中位数为 13.48 µs。两者与整次检测的计时分开采集，不能直接相加或据此推算精确占比。没有显卡也可以运行上面的两条离线命令，核对记录、复现一次消除误亮的过程。
