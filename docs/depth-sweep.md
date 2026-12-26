# When should you split a batch?

A detector can process 131 independent exposures in one launch. The cost depends on how many **distinct Z coordinates** the exposures share. This example changes only the Z offset of each exposure. The 100,000 targets still produce the same 608 local ghost positions, translated along with their targets.

Run the [example](../examples/depth_sweep.py) from the source checkout with Python and NumPy.

```sh
python -m examples.depth_sweep
```

The default run checks all 131 sets of coordinates with the CPU reference and calls the same host packer used by HIP and CUDA. The byte counts below come from the packed arrays. No GPU, driver or clock is involved.

## One batch or nine?

The original [Radeon input](radeon.md) cycles through 11 offsets spaced six depth levels apart. Each exposure spans 12 consecutive levels. Align all exposures to use the same 12 levels, or space them 12 levels apart so none overlap. For each layout, compare one batch with eight batches of 16 exposures and one of three.

| Depth layout | Unique Z across all 131 | Largest buffer, 1 → 9 batches | Total upload, 1 → 9 batches | Total readback, 1 → 9 batches |
|---|---:|---:|---:|---:|
| Original | 72 | 208,552 → 25,472 | 208,552 → 206,344 | 100,608 → 99,072 |
| Aligned | 12 | 114,232 → 13,952 | 114,232 → 114,184 | 33,536 → 33,536 |
| Disjoint | 1,572 | 2,425,072 → 42,752 | 2,425,072 → 345,616 | 1,676,800 → 198,144 |

All sizes are **bytes**. The largest buffer is the largest single request to the packer. A detector can retain a larger device allocation from a previous call. Upload and readback sum the requested copy sizes over the entire workload. Host temporaries and transfer overhead are excluded.

## Why the difference?

The [packer](../vpo_ops/core.py) gives each exposure its own X and Y indices. All exposures in a call share a sorted Z dictionary. Each occupied XY row needs one 32-bit mask word per 32 distinct Z values, rounded up.

- **Aligned.** A row needs one word with either batch size. Splitting saves little total traffic and adds eight launches.
- **Disjoint.** A single batch needs 50 words per row. Each 16-exposure batch needs six words per row. The final three exposures need two. This reduces transfer volume enough to make split batches worth testing.

To bound the working buffer, split only between complete exposures. Dividing a single exposure can separate the three lines that support a ghost and silently change the result.

## Time the trade-off on your hardware

After [building a matching device module](../README.md#gpu-quick-start), choose **one** command for the visible GPU.

```sh
python -m examples.depth_sweep --backend hip --repeats 101
python -m examples.depth_sweep --backend cuda --repeats 101
```

Each sample covers all 131 exposures, including host packing, device calls, decoding and assembling the result. Input slicing and offset rebasing happen before timing. Every pass checks the result after timing. The example warms up three times and measures one batch first, then nine. The displayed P50 and P99 describe that run. Compare the two rows for each layout on your own device before selecting a batch size.

## 中文速查

同一次调用中的所有时隙共享 Z 坐标字典。固定 10 万目标、131 个时隙和 608 个误亮点，只平移每个时隙的深度，打包大小就会变化。深度完全不重叠时，每批最多放 16 个时隙，最大单次缓冲区从 2,425,072 字节降到 42,752 字节。深度完全对齐时，拆批对总传输量影响很小。

默认命令在 CPU 上校验结果并计算字节数。设备耗时需要单独实测。拆分时必须保留每个时隙的完整目标集合，否则可能漏检误亮点。
