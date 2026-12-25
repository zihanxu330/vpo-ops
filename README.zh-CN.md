# VPO · 三维投影算子库

[English](README.md) · v0.2.0 · Python 3.10 及以上 · NumPy 1.24 及以上

本库检测一次曝光中意外亮起的体素，也可批量检测多个相互独立的时隙。假设每个目标同时提供 XY、XZ 和 YZ 三条正交投影线。若一个非目标位置的三条投影线在同一时隙内均已开启，该位置就是幽灵体素。模型采用整数坐标，暂不考虑光束宽度和散射。

**[Radeon Cloud 实测与复现](docs/radeon.md)** · [HIP 原始数据](docs/hip-gfx1100.json) · [CUDA 实测](docs/validation.md) · [三点误亮示例](examples/exposure.py)

![三个目标点各提供一条经过原点的投影线，在原点形成幽灵体素。](docs/ghost.svg)

同一张 AMD Radeon（gfx1100）上，将 131 个时隙的逐隙检测合成一次批处理，中位耗时从 **21.445 ms 降至 4.490 ms**。两种方式都从 10 万个合成目标中检出 608 个预设误亮点。**4.78 倍**仅比较同卡两种检测方式。[CUDA 数据](docs/cuda-sm89.json)在另一台 Windows 设备上独立采集。

## 第一次运行

在包含 pyproject.toml 的目录执行。若已安装 NumPy，可跳过第一条。第二条演示如何只改动时隙边界来消除误亮，第三条在本机核对 Radeon 报告，无需 GPU。

```sh
python -m pip install .
python -m examples.exposure --backend cpu
python -m tools.report hip docs/hip-gfx1100.json
python -m unittest discover -s tests -v
python -m examples.demo --backend cpu --output demo.html
```

打开生成的本地 HTML，在页面右上角切换中文。四个示例可以旋转和缩放，并展示删除、补入目标对三投影的影响。页面使用生成时核对过的算子结果，可离线打开。源码包中附带测试、示例和验收脚本，pip 安装的 Python 包只含算子和设备源文件。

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

执行 `python -m tools.report cuda cuda.json` 或 `python -m tools.report hip hip.json` 检查本地报告中的内核源码摘要、统计和预期值。没有 GPU 也可用 `python -m tools.report cuda docs/cuda-sm89.json` 核验随附报告。报告自洽性核验不能证明设备身份，请保留原始运行记录。

## 接口约定与性能

- 单次检测传入整数三元组序列或形状为 (N, 3) 的整数数组。重复输入按同一目标处理，负数有效，浮点数和布尔值会报错。返回按字典序排列的去重三元组元组。多次曝光可用批量接口，保留时隙边界。
- CPU 使用集合求交，两种 GPU 后端共用逐字位掩码内核。批量输入建议使用 NumPy 数组。主机完成坐标压缩、掩码打包与结果解码。在同一线程中复用 Detector 和设备缓冲区，使用期间保持设备与上下文不变。
- 单份 GPU 打包缓冲区上限为 256 MiB，输出上限为 200 万个幽灵体素。超过限制会抛出 MemoryError，主机还需临时内存。
- 基准从 50 × 50 × 40 点阵移除原点，另加一个孤立点，预期仅找回原点。计时包含预热后的打包、传输、运算与解码，排除样本生成、编译与设备初始化。可用 `python -m vpo_ops.verify --backend cpu --repeats 11` 复测 CPU。该样本只衡量单次检测，不能外推整机显示帧率。

## 验证范围与授权

HIP 已在 Linux、gfx1100 和 hipcc 上实测，CUDA 已在 Windows、RTX 4060 Laptop GPU 和 Clang NVPTX 上实测。[Radeon 复现说明](docs/radeon.md)记录了编译器适配步骤。gfx90a、gfx942 和 gfx1100 的[离线检查](docs/amd-offline.md)使用单独的设备代码分支。Linux CUDA、NVCC 和 Windows HIP 仍需另行验证。

本包自有代码采用 [MIT 许可证](LICENSE)。第三方依赖、编译器与驱动遵循各自的许可证。
