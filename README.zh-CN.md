# VPO · 三维投影算子库

[![Portable operator tests](https://github.com/zihanxu330/vpo-ops/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/zihanxu330/vpo-ops/actions/workflows/tests.yml)

[English](README.md) · Python 3.10 及以上 · NumPy 1.24 及以上 · [MIT 许可](LICENSE)

用 CPU、AMD HIP 或 NVIDIA CUDA 检测单次曝光或多个独立时隙中的幽灵体素。三个目标点提供的 XY、XZ、YZ 投影线可能在第四个位置相交，导致该位置意外亮起。VPO 按时隙返回这些额外的亮点。

![三个目标点各提供一条经过原点的投影线，在原点形成幽灵体素。](docs/ghost.svg)

## 批处理能节省多少时间？

在 AMD Radeon Cloud（设备报告 `gfx1100`，未识别具体零售型号）上，把 131 次逐隙检测合成一次批处理，检测耗时中位数从 21.445 ms 降至 4.490 ms，前后比值为 **4.78 倍**。两条路径均从 10 万个合成目标中检出全部 608 个预设误亮点，所在时隙也全部正确。

| 实测环境 | P50，逐隙 → 批量 | P99，逐隙 → 批量 | 中位数之比 | 原始数据 |
|---|---:|---:|---:|---|
| [AMD Radeon Cloud（gfx1100）· HIP（实验性）· Linux](docs/radeon.md) | 21.445 → 4.490 ms | 21.824 → 5.017 ms | **4.78×** | [gfx1100](docs/hip-gfx1100.json) |
| [RTX 4060 Laptop · CUDA · Windows](docs/validation.md) | 21.031 → 7.399 ms | 37.380 → 9.513 ms | **2.84×** | [sm_89](docs/cuda-sm89.json) |

**只在同一行内比较**。每行用同一张卡，每条路径各测 101 次。两次实验使用的机器、系统和编译器不同。计时包含主机打包、传输、GPU 运算与解码，不含调度、显示指令生成和物理成像。

**复现请使用[验证快照 `rocm-validation-2026-12-26`](https://github.com/zihanxu330/vpo-ops/tree/rocm-validation-2026-12-26)（[固定提交 `26458e0`](https://github.com/zihanxu330/vpo-ops/commit/26458e02b90344e15406479e9e9f8c1e465058dc)）。** 该快照包含原始计时数据及离线校验工具。克隆仓库后，先执行 `git checkout 26458e02b90344e15406479e9e9f8c1e465058dc`，再运行下面的命令。[验证发布页](https://github.com/zihanxu330/vpo-ops/releases/tag/rocm-validation-2026-12-26)提供源码压缩包与复现说明。检测接口和内核仍为 **0.2.0**；[原始标签](https://github.com/zihanxu330/vpo-ops/tree/v0.2.0) 发布在 Radeon 实测之前。当前 `main` 分支用于后续开发。详见[更新记录](CHANGELOG.md)。

## 在 CPU 上体验

从仓库根目录执行。第一个示例只调整时隙边界，将一个目标移至另一时隙。三个目标的坐标保持不变，`(121, -282, 120)` 处的误亮随之消失。

```sh
python -m pip install .
python -m examples.exposure --backend cpu
python -m examples.demo --backend cpu --output demo.html
```

本地打开 `demo.html`，可切换中文，旋转和缩放四个场景。页面使用预先算好的检测结果，可以离线查看。仓库包含示例、测试和工具，pip 安装的 Python 包包含算子和设备源文件。

### 无需 GPU 即可核对实测数据

```sh
python -m tools.report hip docs/hip-gfx1100.json
python -m tools.report cuda docs/cuda-sm89.json
python -m examples.depth_sweep
python -m unittest discover -s tests -v
```

前两条命令校验输入与内核源码摘要、复算计时数据，并单列各阶段诊断结果。[深度分布示例](docs/depth-sweep.md)展示了目标数量相同的情况下，缓冲区大小如何随深度重叠程度变化。

## Python 接口

```python
from vpo_ops import detect_ghosts
points = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
print(detect_ghosts(points))                 # ((0, 0, 0),)
print(detect_ghosts(points + [(0, 0, 0)]))  # ()
```

## GPU 构建与验收

使用 64 位小端主机，每个进程仅暴露一张 GPU。在可写的源码目录执行相应命令，报告文件名需尚未存在。驱动、编译器和运行库由使用者在目标环境单独安装。

| 设备 | 所需环境 | 构建并运行验收 |
|---|---|---|
| NVIDIA CUDA | NVIDIA 驱动，nvcc 或带 NVPTX 的 Clang | `python accept.py cuda --arch sm_89 --repeats 101 --output cuda.json` |
| AMD HIP（实验性） | Linux ROCm 开发环境，含 hipcc 与 rocminfo | `python -m tools.radeon --repeats 101 --output hip.json` |

按实际硬件修改 CUDA 架构。HIP 默认从 rocminfo 识别，若有多种架构，需用 `--arch` 指定可见设备 0 的目标。若编译器直接生成 AMDGPU ELF，也可用 `python accept.py hip --output hip.json`。仅 `accept.py` 支持 `--compiler`，可用 `VPO_HIP_LIBRARY` 指定 HIP 库。显式请求 GPU 时，驱动缺失、模块过期或计算错误都会报错。

验收脚本执行单元测试、65 组随机小样本与 CPU 对照以及两组各含 10 万点的合成测试，仅在全部通过后写出报告。无上传操作。若只需要编译，可执行 `python -m vpo_ops.build cuda --arch sm_89` 或 `python -m vpo_ops.build hip --arch gfx942`，架构请按设备调整。默认模块位于导入的包目录下的 `_modules`。安装到其他目录后，建议在构建和运行前将 `VPO_OPS_DIR` 设为同一个可信、可写的绝对路径。

```python
import numpy as np
from vpo_ops import Detector
points = np.array([[1,0,0], [0,1,0], [0,0,1]], dtype=np.int32)
with Detector("cuda") as op:  # 实验性 AMD 后端使用 "hip"
    print(op.detect(points))
```

## 一次检测多个时隙

按时隙顺序拼接整数坐标，边界数组从 0 开始，以点数结束，相邻值相同表示空时隙。以下三个点全部放在同一时隙时会在原点产生幽灵点，分成两个时隙后幽灵点消失。

```python
from vpo_ops import Detector
points = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
with Detector("cpu") as op:
    assert op.detect_batch(points, [0, 2, 3]) == ((), ())
    assert op.detect_batch(points, [0, 3]) == (((0, 0, 0),),)
```

GPU 将时隙编号分别编码到 X、Y 索引，一次启动内核即可检测整个非空批次。不同组共享 Z 坐标字典。若组间深度跨度大且取值差异多，可沿组边界拆批以控制内存。

构建后执行 `python -m vpo_ops.profile --backend cuda --repeats 101 --output timing.json`，也可将 cuda 换成 hip。合成测试含 131 个时隙、10 万目标点和 608 个预设幽灵点，每种模式预热 3 次。脚本在相同设备上分别执行 131 次单隙检测和 1 次批量检测，检测耗时包含主机打包、传输、设备计算与解码，不含生成数据、编译和比对。另行诊断打包、传输调用、设备事件区间及解码，事件同步会引入额外开销。各阶段分位数不能相加，超出 16.67 毫秒的计数仅针对检测。

用 `python -m tools.report hip hip.json` 或 `python -m tools.report cuda cuda.json` 核对新生成的验收报告。报告自洽性校验不能证明设备身份，请保留原始运行记录。

## 接口约定与性能

- 每个时隙按三条正交投影线的交点判断误亮，模型忽略光束宽度与散射。
- 单次检测传入整数三元组序列或形状为 (N, 3) 的整数数组。重复输入按同一目标处理，负数有效，浮点数和布尔值会报错。返回按字典序排列的去重三元组元组。多次曝光可用批量接口，保留时隙边界。
- CPU 使用集合求交，两种 GPU 后端共用逐字位掩码内核。批量输入建议使用 NumPy 数组。主机完成坐标压缩、掩码打包与结果解码。在同一线程中复用 Detector 和设备缓冲区，使用期间保持设备与上下文不变。
- 单份 GPU 打包缓冲区上限为 256 MiB，输出上限为 200 万个幽灵体素。超过限制会抛出 MemoryError，主机还需临时内存。
- 基准从 50 × 50 × 40 点阵移除原点，另加一个孤立点，预期仅找回原点。计时包含预热后的打包、传输、运算与解码，排除样本生成、编译与设备初始化。可用 `python -m vpo_ops.verify --backend cpu --repeats 11` 复测 CPU。该样本只衡量单次检测，不能外推整机显示帧率。

## 验证范围与授权

HIP 已在 Linux、gfx1100 和 hipcc 上实测，CUDA 已在 Windows、RTX 4060 Laptop GPU 和 Clang NVPTX 上实测。[Radeon 复现说明](docs/radeon.md)记录了编译器适配步骤。gfx90a、gfx942 和 gfx1100 的[离线检查](docs/amd-offline.md)使用单独的设备代码分支。Linux CUDA、NVCC 和 Windows HIP 仍需另行验证。

本包自有代码采用 [MIT 许可证](LICENSE)。第三方依赖、编译器与驱动遵循各自的许可证。
