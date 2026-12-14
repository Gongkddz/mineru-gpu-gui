# 基准方法

所有公开数字都能在 [`benchmark/results/`](../benchmark/results/) 中找到对应 JSON。
本仓库不重新分发测试用 PDF（第三方产品手册）或生成的 Markdown/图片。

## 1. 机器与软件

| 项 | 值 |
|---|---|
| CPU | Intel Core i7-8565U，4 核 8 线程，无 AVX512-BF16 |
| 内存 | 16 GB |
| 独显 | NVIDIA GeForce MX150，4096 MiB 显存，Pascal / sm_61 |
| 核显 | Intel UHD Graphics 620（2019 年驱动 25.20.100.6617） |
| 系统 | Windows 11 |
| MinerU | 3.4.0，本地 `pipeline` 依赖 |
| 后端 | `hybrid-engine`，默认 medium effort |
| VLM | `MinerU2.5-Pro-2605-1.2B`，`transformers 4.57.6`，batch size 1 |
| NVIDIA 驱动 | 582.78（32.0.15.8278，CUDA 13.0） |
| PyTorch | 2.11.0+cu126 / torchvision 0.26.0+cu126 |
| DirectML 探索环境 | torch-directml 0.2.5.dev240914，torch 2.4.1+cpu |

## 2. 完整转换基准

样张：厂商 2 页产品手册（本仓库不分发，文件名 `sample_2pages.pdf`），共 2 页、含中文文本与图片。
每个配置都通过 GUI 的真实转换代码路径运行：

```powershell
.\.venv\Scripts\python.exe .\tools\run_gui_conversion.py `
  --pdf .\benchmark\runs\cuda_fp16\sample_2pages.pdf `
  --device cuda --vlm-dtype float16 `
  --log .\benchmark\runs\cuda_fp16\conversion.log `
  --result-json .\benchmark\runs\cuda_fp16\result.json
```

`run_gui_conversion.py` 复用 `PdfConverterApp._convert_one_inner`：相同的 mineru 定位、相同的
`MINERU_DEVICE_MODE` / `CUDA_VISIBLE_DEVICES` / `MINERU_VLM_DTYPE` 子进程环境、相同的输出移动逻辑。
`--vlm-dtype` 只是显式模拟 GUI 在对应硬件上的自动选择：

| 运行 | `--device` | `--vlm-dtype` | 说明 |
|---|---|---|---|
| `cpu` | `cpu` | `float32` | 最终 CPU 自动策略 |
| `cuda` | `cuda` | 不传（auto） | 未优化时的 GPU 默认 bf16 |
| `cuda_fp16` | `cuda` | `float16` | 最终 Pascal GPU 自动策略 |

计时由 `time.perf_counter()` 包住 `_convert_one`（包含进程启动、模型加载、推理和输出后处理）。
每个配置单次运行，未做多次取平均；这是工程实测，不是严格的统计基准。
`vlm_predict_seconds` 从 MinerU 日志的 `Predict: ... [162.14s/it]` 行读取并四舍五入到 0.01 s，
其余时间包括布局、OCR、公式/表格识别、启动和服务通信等。

**输出一致性检查**：读取三次输出 Markdown 的 UTF-8 文本并比较字节哈希；提炼图片文件列表
（文件名即内容 SHA-256 命名的 JPEG）比较集合哈希。GPU bf16 与 fp16 的 Markdown SHA-256
相同；CPU 与 GPU 仅有一处标题级别字符差异。

## 3. 算子微基准

```powershell
# CUDA（项目环境）
.\.venv\Scripts\python.exe .\tools\microbench.py --backend cuda `
  --results .\benchmark\microbench_cuda.json

# DirectML（隔离环境）
.\.venv-directml\Scripts\python.exe .\tools\microbench.py --backend directml `
  --device-index 1 --results .\benchmark\microbench_igpu_directml.json
```

- dtype：float32；CPU 线程数 4；
- 矩阵乘：2048×2048，2 次预热 + 15 次平均；
- 卷积：输入 `1×3×640×640`，64 个 3×3 输出通道（padding=1），2 次预热 + 6 次平均；
- GPU（CUDA）在计时前后调用 `torch.cuda.synchronize()`；DirectML 用一次 D2H 同步；
- 对 CUDA / DirectML 卷积结果与 CPU 参考结果取最大绝对误差，CUDA 与核显都是 `9.54e-6`，
  独显 DirectML 为 `1.05e-5`，说明 DirectML 的计算是正确的，只是慢；
- `dtype_probe_on_mx150` 是额外的 4096×4096 矩阵乘探针（4 次平均），用于解释为什么 bf16
  在 Pascal 上不划算。

CPU 相对于不同 torch 环境要做正确对比：CUDA 的加速比是与 `torch 2.11` CPU（80.35 / 34.73 ms）；
DirectML 设备的加速比是与**它自己环境的** `torch 2.4.1` CPU（106.31 / 31.69 ms）。
两者不能混用基准。详见 `microbench.json` 的 `derived_speedups`。

## 4. 复现的边界

- GPU DirectML 实验环境没有接入 GUI；它只用于回答“Intel 核显是否值得加速”。
- 没有在公开 CI 上跑 GPU 基准；GitHub Actions 只跑纯函数的单元测试，不需要 MinerU 或 GPU。
- 时间是同一台机器的单次结果；其他驱动、显卡、MinerU 版本、文档长度或 VLM/HTTP 后端下会变化。
- 4 GB 显存是硬约束：GPU 峰值曾到约 4005 MiB / 4096 MiB；长文档建议先小范围试跑。
