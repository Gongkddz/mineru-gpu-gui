# MinerU GUI GPU 加速支持与实测

日期：2026-12-15  
目标机器：一台 Windows 11 轻薄本，Intel Core i7-8565U（4 核 8 线程，无 AVX512-BF16），16 GB 内存，
Intel UHD Graphics 620 核显 + NVIDIA GeForce MX150 4 GB 独显，Windows 11。

## 1. 结论

| 路线 | 结论 | 证据 |
|---|---|---|
| NVIDIA MX150 独显，CUDA | **可用，已接入 GUI 并设为“自动”首选** | 2 页样张 `hybrid-engine` 从调优后的 CPU float32 **349.57 s** 降到 GPU float16 **211.56 s**，整链路 **1.65×**、VLM 阶段 **1.82×** 加速；矩阵乘/卷积微基准约 **4×** |
| Intel UHD 620 核显，DirectML | **能正确计算，但在本机上不能加速；未接入 GUI** | 2048 矩阵乘比同环境 CPU 慢 **1.72×**，640×640 卷积慢 **4.90×** |
| 不调 dtype 的 GPU 默认（bfloat16） | 能跑，但远慢于 fp16 | 同一 GPU 同一 PDF 用时 **714.41 s**；VLM `Predict` 阶段 653.75 s，而 fp16 为 162.14 s |

**建议：本机使用 `自动（优先 NVIDIA 独显）`。** 核显这条路已实测，不值得在这台 UHD 620 机器上作为生产加速方案。

## 2. 根因

原先“只能 CPU”是三层原因叠加：

1. **驱动太旧**：NVIDIA 驱动是 425.54（2019 年，最高 CUDA 10.1），无法满足环境里 PyTorch CUDA 运行时。
2. **PyTorch 构建不含 Pascal 内核**：原环境是 `torch 2.11.0+cu128`。本机实测其
   `torch.cuda.get_arch_list()` 为空；换成 `cu126` 后包含
   `sm_50, sm_60, sm_61, sm_70, sm_75, sm_80, sm_86, sm_90`，MX150（算力 6.1）才可运行。
3. **GUI 从未指定推理设备，且打包后找不到项目 `.venv`**：
   - 原 GUI 只调用 `nvidia-smi` 显示显存，从不设置 `MINERU_DEVICE_MODE`。
   - PyInstaller 打包后 `__file__` 位于临时解包目录，`.venv` 查找失败，回退到 PATH 上的
     `...\Python312\Scripts\mineru.exe`（该环境没有 torch），而不是项目 `.venv` 的 mineru。
   - 此外，MinerU2.5-Pro 配置为 `bfloat16`、加载代码固定 `dtype: "auto"`；Pascal 和老 i7
     均无原生 bf16 加速，bf16 仿真让 VLM 阶段非常慢（详见第 4 节）。

## 3. 已做的修改

### 3.1 系统与 Python 环境（本机）

- **NVIDIA 驱动 582.78**（DCH，32.0.15.8278，CUDA 13.0，仍支持 Maxwell/Pascal/Volta）。
  安装包为 NVIDIA 官方 582.78，签名有效，860+ MB；解压后针对本机 MX150 的精确子系统
  `SUBSYS_10001A58` 选择 `nvrzi.inf`，用 `pnputil /add-driver ... /install` 安装为 `oem51.inf`。
  第一次带 `-clean` 的 NVIDIA 安装器以 `0xE4000020`（需要重启后继续）退出，并留下旧显示驱动
  被移除的状态；由于不能中断当前会话，改为直接安装 INF，**未重启即验证成功**。
- **PyTorch 换成 cu126 构建**：`torch 2.11.0+cu126`、`torchvision 0.26.0+cu126`
  （原来分别为 `+cu128`）。更老的 GPU 请保留 cu126，不要升到 cu128/cu130，它们不再包含 sm_61。
- **VLM dtype 本地补丁**：为 `.venv` 内 MinerU 3.4.0 的
  `mineru/backend/vlm/vlm_analyze.py` 增加 `MINERU_VLM_DTYPE` 环境变量支持
  （可设 `float16` / `bfloat16` / `float32`，不设则保持 `auto`）。
  `tools/apply_mineru_vlm_dtype_patch.py` 可幂等重打补丁（首次运行会在原文件旁生成 `.orig` 备份）。
- 官方驱动安装包不随仓库分发；请从 NVIDIA 官网下载 582.78。本次安装踩过的坑见
  [ENGINEERING_LOG.md](ENGINEERING_LOG.md)。

### 3.2 GUI（`pdf_converter_gui.py`，已重建 `dist\pdf_converter_gui.exe`）

- 冻结后从 EXE 所在目录**向上查找项目 `.venv`**，不再依赖临时 `__file__` 或 PATH 上错误的 mineru。
- 启动后**后台探测真实 PyTorch CUDA 状态**（驱动、torch 构建、设备能力、显存），状态栏显示
  “CUDA 就绪：NVIDIA GeForce MX150 | 4095 MB | 计算能力 6.1 | 驱动 582.78 | 建议并行 1”。
- 新增**推理设备**下拉框：
  - `自动（优先 NVIDIA 独显）`：CUDA 真正可用才用 GPU，否则明确用 CPU；
  - `NVIDIA 独显（CUDA）`：不可用时点击开始会被拒绝并给出驱动/环境诊断，不会静默回退；
  - `仅 CPU（不使用 GPU）`。
- 子进程显式设置 `MINERU_DEVICE_MODE`、`CUDA_VISIBLE_DEVICES`；CPU 模式还会清空
  `CUDA_VISIBLE_DEVICES`，防止意外占用独显。
- VLM dtype 策略：CPU → `float32`；CUDA 算力 < 8.0（Pascal/Maxwell/Volta）→ `float16`；
  更新显卡 → 保留 `auto`（bf16）。这些值只在已打本地补丁的 MinerU 上生效，未打补丁时
  环境变量被忽略、仍按原 `auto` 运行。
- 并行数建议改为按“**空闲显存** - 2 GB 保留”估算；4 GB 显存建议 **1** 个转换进程。
  并发数 = 独立 mineru 进程数，每个进程都会加载自己的模型，4 GB 下不要手动调高。
- 单文件超时从 15 分钟放宽到 **2 小时**（`CONVERSION_TIMEOUT_SECONDS = 7200`）。原超时对
  GPU 小显存长文档过紧；实测 2 页样张在优化前 GPU 上就用了 11 分 54 秒。仍可随时点“取消”。
- 新增无界面自检：`pdf_converter_gui.exe --diagnose <输出.json>`，写入
  mineru/Python 路径、nvidia-smi 信息、torch CUDA 探测、诊断结论、`vlm_dtype_patch_applied`。
- 子进程日志强制 UTF-8，PyInstaller 重建为 `console=False`；新增 19 个单元测试全部通过。

重建命令（在项目根目录）：

```powershell
.\.venv\Scripts\python.exe -m PyInstaller --noconfirm --clean .\pdf_converter_gui.spec
```

## 4. 为什么强制了 VLM dtype

`MinerU2.5-Pro-2605-1.2B` 的 `config.json` 是 `bfloat16`，MinerU 3.4 用
`Qwen2VLForConditionalGeneration.from_pretrained(..., dtype="auto")` 加载，于是所有设备都用了
bf16。本机两种硬件都没有原生 bf16 加速：

- MX150（Pascal，6.1）上 4096×4096 矩阵乘（单次，GPU）：fp32 0.1349 s / fp16 0.1316 s /
  **bf16 0.2361 s**；bf16 比 fp16/fp32 慢约 1.8×。
- i7-8565U 上同一 bf16 矩阵乘甚至超过 2 分钟仍未完成；换成 fp32 后 CPU 整条链路 349.57 s 完成。

实测在 MX150 上把 VLM 从 bf16 改为 fp16：

- 总时长 714.41 s → **211.56 s（3.38×）**；
- `Predict` 阶段 653.75 s → **162.14 s**；
- 生成的 Markdown 与 bf16 版本**字节完全一致**（SHA-256 前 16 位 `aa7021207cf8052f`），
  5 张图片的哈希也一致。

因此 GPU fp16 对比 CPU fp32 是 **1.65×** 端到端加速；对比“原来未调优的 CPU bf16”提升更大，
但原 CPU bf16 无法在合理时间内完成整页，未给出完整整链路倍数。

## 5. 实测数据（2 页样张）

样张：`Lepton系列产品选型册(1).pdf` 的前 2 页（复制到
`benchmark/samples/sample_2pages.pdf`），后端 `hybrid-engine`，默认 medium effort，
`transformers` 本地 VLM 引擎，batch size 1，同一台机器，单次运行。汇总结果在
`benchmark/results/conversion.json`；原始日志因含本机绝对路径未公开。

| 配置 | 设备 / dtype | 总用时 | `Predict`（VLM） | 相对 CPU float32 |
|---|---|---:|---:|---:|
| CPU | cpu / float32 | 349.57 s | 295.25 s | 1.00× |
| GPU（初始默认） | cuda / auto=bf16 | 714.41 s | 653.75 s | 0.49×（比 CPU 慢） |
| **GPU（最终自动策略）** | **cuda / float16** | **211.56 s** | **162.14 s** | **1.65×** |

阶段观察（GPU fp16）：布局推理 2/2 页约 2.1 s，VLM `Predict` 162 s，OCR-det 25/25 约 0.5 s，
是典型的 VLM 解码占主导。GPU 显存峰值约 4005 MiB / 4096 MiB（`nvidia-smi`），已接近 4 GB 上限。

### 输出一致性

| 对比 | Markdown | 图片 |
|---|---|---|
| GPU bf16 vs GPU fp16 | 字节完全相同；SHA-256 `aa7021207cf8052f8e2622b84214f9d25def5ec2e75c08fcc978238998b24cc4` | 5 张，文件名/哈希一致 |
| CPU float32 vs GPU fp16 | 相似度 0.9999；仅一处标题级别 `#` vs `##`（源文件 1 个字符差异） | 5 张，文件名/哈希一致 |

### 原生算子微基准

`tools/microbench.py`：float32，2048×2048 矩阵乘 15 次平均、`1×3×640×640 → 1×64×640×640`
k3 卷积 6 次平均，4 个 CPU 线程。汇总结果 JSON 见 `benchmark/results/microbench.json`。

| 后端 | 设备 | torch | 矩阵乘 ms | 卷积 ms | 矩阵乘 GFLOPS |
|---|---|---|---:|---:|---:|
| CPU | i7-8565U | 2.11.0+cu126 | 80.35 | 34.73 | 213.81 |
| CUDA | MX150 | 2.11.0+cu126 | **18.73** | **8.69** | 917.16 |
| DirectML | MX150 | 2.4.1+cpu（直接环境自带） | 36.17 | 42.15 | 475.02 |
| DirectML | Intel UHD 620 | 2.4.1+cpu | 182.70 | 155.10 | 94.03 |
| CPU（DirectML 同环境） | i7-8565U | 2.4.1+cpu | 106.31 | 31.69 | 161.60 |

- CUDA MX150 vs CPU 2.11：矩阵乘 **4.29×**、卷积 **4.00×** 加速；CUDA 卷积相对 CPU 的最大绝对误差为
  `9.54e-6`（float32）。
- DirectML UHD 620 vs 同环境 CPU：矩阵乘慢 **1.72×**、卷积慢 **4.90×**；其卷积相对 CPU 最大误差
  `9.54e-6`，说明计算正确，只是速度不划算。
- DirectML MX150 也明显慢于 CUDA（矩阵乘 1.93×、卷积 4.85×），因此 NVIDIA 显卡优先 CUDA。

## 6. 核显探索记录

- 在一个隔离环境（本地命名为 `.venv-directml`，不随仓库分发）安装
  `torch-directml 0.2.5.dev240914` + `torch 2.4.1+cpu`。
  DirectML 能枚举出两个设备：`0 = NVIDIA GeForce MX150`、`1 = Intel(R) UHD Graphics 620`，
  两者都执行了矩阵乘与卷积，数值校验通过。
- 但上表显示 UHD 620 的矩阵乘/卷积比同环境 CPU 慢 1.7–4.9 倍。对本机这种旧核显（Gen9）与老驱动
  （Intel 25.20.100.6617），DirectML 不是有效的加速路线；且 MinerU 3.4 的本地 pipeline 只有
  torch 的 CUDA/MPS/NPU 等设备路径，没有 Intel 核显/DirectML 后端，强行接入需要改模型加载与
  算子。不建议投入。
- 官方 MinerU 4.x 的 Windows 基础包声称通过 ONNX DirectML 支持 Intel/AMD/NVIDIA 的 GPU 加速
  （见参考链接）。但升级到 4.x 会改变 CLI、配置与输出目录结构（当前 GUI 为 3.4.0 的
  `-b hybrid-engine` 设计），且本机核显微基准没有显示加速潜力，因此本次没有把 4.x 当作生产方案。
- 结论：**独显可加速且已接入；核显“能跑”但本机不快，未接入默认路径。**

## 7. 使用与自检

```powershell
# 直接启动（默认“自动”，后台探测完成后状态栏显示绿色 CUDA 就绪）
.\dist\pdf_converter_gui.exe

# 无界面诊断（需要 PowerShell 等它结束）
Start-Process -FilePath .\dist\pdf_converter_gui.exe `
  -ArgumentList '--diagnose', "$env:TEMP\mineru_gpu_diagnostics.json" -Wait
Get-Content "$env:TEMP\mineru_gpu_diagnostics.json"
```

- 启动后 GPU 探测通常几秒内完成（冷启动可能十几秒）；状态栏还是“GPU 检测中…”时点开始，
  程序会提示稍等。
- 若显示“CUDA 不可用”，日志会说明原因（驱动过旧 / torch 构建架构不含该显卡 / 未检测到
  NVIDIA 显卡）。修复驱动或环境后点“刷新 GPU 信息”。
- 升级/重装 MinerU 后需重打 VLM dtype 补丁：

  ```powershell
  .\.venv\Scripts\python.exe .\tools\apply_mineru_vlm_dtype_patch.py
  ```

  然后 `--diagnose` 应显示 `"vlm_dtype_patch_applied": true`。若 MinerU 版本变化导致找不到
  预期代码块，脚本会报错且不改文件，需要人工适配。
- 本机 4 GB 显存下 `hybrid-engine` 已实测完成 2 页；长文档/多图/高 effort 可能 OOM。
  遇到 OOM 时可把推理设备切到“仅 CPU”（GPU 显存不足不影响 CPU 模式）或在启动前关闭其他占显存程序。

## 8. 回退与注意事项

- 旧版 EXE 与原始 MinerU VLM 文件的本机备份不随仓库分发；公开仓库只保留源码、
  测试、汇总结果和可复现的补丁脚本。
- 若要恢复旧 torch：可重新安装 `torch==2.11.0+cu128 torchvision==0.26.0+cu128`；但这样 Pascal
  MX150 将无法使用 CUDA，不推荐。
- 不建议对当前驱动状态运行 `setup.exe -clean`（会再次要求重启）。再次安装官方完整驱动包
  （不加载 INF）前请准备重启。当前驱动已工作且无需重启。
- 这是本地补丁与本地实测结果；换机器、升级 MinerU/PyTorch/驱动、或改为 VLM/HTTP 后端后，
  加速比会变化。4 GB 显卡低于 MinerU 官方对 pipeline/hybrid 的推荐显存量，本报告仅证明本机
  这 2 页样例可完成，不代表所有文档都安全。

## 9. 参考

- MinerU FAQ：Windows CUDA acceleration / MinerU 4.x Windows GPU（ONNX DirectML、llama.cpp）：
  <https://opendatalab.github.io/MinerU/faq#windows-cuda-acceleration>
- MinerU Extension Modules（4.x 安装与引擎说明）：
  <https://opendatalab.github.io/MinerU/quick_start/extension_modules>
- NVIDIA GeForce Security Update Driver 582.78：
  <https://www.nvidia.com/en-us/drivers/details/280034/>
- NVIDIA 582.78 Release Notes（支持 Maxwell/Pascal/Volta 与 Windows 10/11）：
  <https://us.download.nvidia.com/Windows/582.78/582.78-win11-win10-release-notes.pdf>
- PyTorch cu126 wheel 索引（本机使用的构建来源）：
  <https://download.pytorch.org/whl/cu126/torch/>
- torch-directml（DirectML 探索用隔离环境）：
  <https://pypi.org/project/torch-directml/>
