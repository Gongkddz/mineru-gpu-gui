<p align="center">
  <img src="docs/assets/banner.svg" alt="MinerU GPU GUI — 让 Pascal / 老 NVIDIA 显卡重新跑起 MinerU" width="100%">
</p>

<p align="center">
  <a href="https://github.com/Gongkddz/mineru-gpu-gui/releases"><b>下载 Release</b></a> ·
  <a href="docs/GPU_SUPPORT.md">实测报告</a> ·
  <a href="docs/ENGINEERING_LOG.md">工程复盘</a> ·
  <a href="docs/BENCHMARK.md">基准方法</a> ·
  <a href="#快速开始">快速开始</a>
</p>

<p align="center">
  <a href="https://github.com/Gongkddz/mineru-gpu-gui/actions/workflows/tests.yml"><img alt="Tests" src="https://github.com/Gongkddz/mineru-gpu-gui/actions/workflows/tests.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-1f8a70.svg"></a>
  <a href="https://github.com/Gongkddz/mineru-gpu-gui/releases"><img alt="Release" src="https://img.shields.io/github/v/release/Gongkddz/mineru-gpu-gui?display_name=tag&color=1f8a70"></a>
  <img alt="Platform" src="https://img.shields.io/badge/Windows-10%20%7C%2011-2563a5?logo=windows&logoColor=white">
  <img alt="CUDA" src="https://img.shields.io/badge/CUDA-12.6-76b900?logo=nvidia&logoColor=white">
</p>

**把 MinerU 3.4.0 的 PDF → Markdown 图形界面，从“只能用 CPU”推进到“Pascal 老 NVIDIA 显卡也能 CUDA 加速”。**
这个仓库不只记录一个环境变量开关——它把**驱动、PyTorch 内核、打包后的进程环境、VLM dtype**
四层问题串起来解决，并留下可复现的实测数据、弯路复盘和硬件淘汰结论。

> **实测一句话：** 2 页样张的 `hybrid-engine` 转换，从默认 GPU bf16 的 **714.41 s** 优化到 GPU fp16 的 **211.56 s**；
> 比调优后的 CPU float32（349.57 s）快 **1.65×**；算子级矩阵乘/卷积约 **4×**。
> 但直接“打开 GPU”的第一版反而比 CPU 慢——这是本仓库最值得记录的坑。

<p align="center">
  <img src="docs/assets/gui-cuda-ready.png" alt="GPU 已就绪的 MinerU PDF 转换工具：NVIDIA GeForce MX150，计算能力 6.1，驱动 582.78，建议并行 1" width="820">
</p>

<p align="center"><sub>真实截图：状态栏只有在 PyTorch 的 <code>torch.cuda.is_available()</code> 为真时才显示绿色的“CUDA 就绪”。</sub></p>

## 为什么值得看

| 层次 | 原来的问题 | 本仓库的处理 |
|---|---|---|
| 硬件/驱动 | 425.54 驱动最多 CUDA 10.1，torch 报 “driver too old” | 升级到 582.78；从官方安装包提取精确匹配 MX150 的 `nvrzi.inf`，用 `pnputil` 无重启完成安装 |
| PyTorch 内核 | `cu128` 不含 Pascal/Maxwell 内核，MX150（sm_61）无法运行 | 换成仍包含 `sm_50…sm_90` 的 `torch 2.11.0+cu126` / `torchvision 0.26.0+cu126` |
| GUI | 只看 `nvidia-smi`；打包后找不到 `.venv`；从未传设备环境变量 | 冻结路径修复、真实 CUDA 后台探测、自动/CUDA/仅 CPU 选择；显式设置 `MINERU_DEVICE_MODE`、`CUDA_VISIBLE_DEVICES`，不可用时拒绝静默回退 |
| 性能陷阱 | MinerU2.5-Pro 的 VLM 是 `bfloat16`，Pascal 和老 CPU 都没有原生 bf16 | 给 MinerU 加 `MINERU_VLM_DTYPE` 补丁；CPU 用 float32，旧 CUDA 用 float16，新显卡保留 auto |
| 其他路线 | 原 GUI 只看独显；不确定 Intel 核显能否加速 | 隔离环境实测 torch-directml + UHD 620：**能算对，但比 CPU 慢 1.72× / 4.90×**，因此不接入 |
| 工程可用性 | 15 分钟固定超时会误杀长文档；没有自检 | 超时放宽到 2 小时；`--diagnose` 输出完整诊断；19 个纯函数单元测试 + GitHub Actions |

**这不是“再套一个 Tkinter 壳”的项目。** 创新点来自对一条旧硬件→新软件链路的分层排障，以及对
“GPU 已打开却更慢”这一反直觉现象的定位和修正。

## 优化效果

<p align="center">
  <img src="docs/assets/benchmark-conversion.svg" alt="完整转换耗时：CPU float32 349.57 秒，GPU bf16 714.41 秒，GPU fp16 211.56 秒" width="100%">
</p>

| 配置（同一台机器、同一份 2 页 PDF） | 端到端 | VLM `Predict` | 相对 CPU float32 |
|---|---:|---:|---:|
| CPU · float32 | 349.57 s | 295.25 s | 1.00× |
| GPU · bf16（默认 auto） | 714.41 s | 653.75 s | 0.49×（比调优 CPU 还慢） |
| **GPU · float16（最终自动策略）** | **211.56 s** | **162.14 s** | **1.65×** |

- **GPU fp16 相对默认 GPU bf16：3.38×**（714.41 → 211.56 s），VLM 阶段 4.03×。
- **GPU bf16 与 fp16 的 Markdown 字节完全一致**（SHA-256 `aa7021207cf8052f…`），5 张图片哈希一致；
  CPU 与 GPU 的文本相似度 0.9999，只有一处标题级别 `#` / `##` 的差异。
- 测试条件、样张、计时边界和所有原始数字见 [docs/BENCHMARK.md](docs/BENCHMARK.md) 与
  [`benchmark/results/`](benchmark/results)。

<p align="center">
  <img src="docs/assets/benchmark-operators.svg" alt="算子速度相对 CPU：CUDA MX150 矩阵乘 4.29 倍、卷积 4.00 倍；DirectML 核显分别为 0.58 倍、0.20 倍" width="100%">
</p>

独立的原生算子微基准进一步说明结果不是偶然：CUDA MX150 的 2048² 矩阵乘 18.73 ms（CPU 80.35 ms，
**4.29×**），卷积 8.69 ms（CPU 34.73 ms，**4.00×**）；而 Intel UHD 620 走 DirectML 的矩阵乘
182.70 ms、卷积 155.10 ms，**都比 CPU 更慢**。数值误差在 `1e-5` 量级，说明核显“能正确计算”，
只是这代 Gen9 核显没有值得接入的速度。

## 工作方式

```mermaid
flowchart LR
  A["pdf_converter_gui.exe<br/>Tkinter onefile"] --> B["后台探测<br/>nvidia-smi + torch.cuda"]
  B --> C{"设备选择"}
  C -->|"自动 / CUDA 可用"| D["mineru 子进程<br/>MINERU_DEVICE_MODE=cuda<br/>VLM dtype=float16（算力<8.0）"]
  C -->|"仅 CPU / CUDA 不可用"| E["mineru 子进程<br/>MINERU_DEVICE_MODE=cpu<br/>VLM dtype=float32"]
  D --> F["MinerU 3.4.0 hybrid-engine<br/>layout → OCR → VLM"]
  E --> F
```

- **GPU 探测在 mineru 自己的 Python 环境中执行**（`python -c` 子进程），因为 `nvidia-smi` 只能说明
  “显卡存在”，不能说明当前 torch 的 CUDA 构建、驱动版本和显卡算力真的匹配。
- **设备选择是显式的**：`自动` 只在 CUDA 真正可用时用独显；选择 `NVIDIA 独显（CUDA）` 而不可用时，
  程序会给出诊断并拒绝开始，不会偷偷改用 CPU。
- **VLM dtype 由 GUI 按设备自动决定**（CPU float32 / Pascal CUDA float16 / 新显卡 auto），通过
  `MINERU_VLM_DTYPE` 传入；这是对 MinerU 3.4.0 的本地补丁，不修改模型权重。
- 并行数的建议按“空闲显存 − 2 GB 保留”估算：4 GB 显存建议 1 个转换进程；CPU 模式默认 2。

## 趟过的弯路

完整叙事在 [docs/ENGINEERING_LOG.md](docs/ENGINEERING_LOG.md)，这里只列最关键的四个：

1. **`setup.exe -clean` 把旧驱动删了、又以 `0xE4000020` 要求重启。**  
   旧服务/驱动文件被占用了（`0x80070005`），正常安装无法继续。我们没有重启用户会话，而是解出官方
   包里的显示驱动 INF，走 `pnputil`；但第一次装到了系统里残留的“幽灵 RTX 5090”上。最终发现只有
   `nvrzi.inf` 精确包含 MX150 的 `SUBSYS_10001A58`，安装为 `oem51.inf` 后立刻成功，**没有重启**。
2. **PyTorch “装了 CUDA 版”仍不够。**  
   原来的 `2.11.0+cu128` 不含 sm_61；换成 `cu126` 才让 MX150 进入 arch list。2.6 GB wheel 的
   `pip` 下载还在 1.1 GB 处断过一次，改用断点续传 + 校验 SHA-256 后安装。
3. **GPU 通了，第一版转换却要 714 秒。**  
   配置里的 VLM 是 `bfloat16`，而 Pascal 没有原生 bf16；dtype 探针显示 bf16 慢约 1.8×，CPU 上的
   bf16 更是超过 2 分钟都做不完一次大矩阵乘。加上 dtype 覆盖并把 CPU 默认改成 float32 后，
   GPU 降到 211.56 秒，CPU 也降到 349.57 秒。
4. **固定 15 分钟超时误杀。**  
   714 秒距 900 秒只差 186 秒；长文档或未优化的 CPU 模式还会更久。把单文件超时改为 2 小时，
   取消仍随时可用。

## 快速开始

> **发布版 EXE 需要后端的 `.venv` 环境。** EXE 只是 GUI 启动器；请按下方步骤准备
> MinerU 3.4.0 + 匹配的 PyTorch，再把 `pdf_converter_gui.exe` 放在项目根目录或 `dist/` 下。
> 完整要求和实测机器见 [docs/GPU_SUPPORT.md](docs/GPU_SUPPORT.md)。

**要求**：Windows 10/11 x64、Python 3.12、可运行 MinerU 3.4.0 的本地 pipeline 环境。
NVIDIA GPU 需支持 CUDA 12.6 的驱动（本机验证 582.78）；MX150 / Maxwell / Pascal 请用 **cu126** PyTorch，
不要用 cu128/cu130。

```powershell
# 1. 在仓库根目录创建隔离环境并安装 MinerU 3.4.0（含本地 pipeline 依赖）
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install "mineru[pipeline]==3.4.0"

# 2. NVIDIA GPU：换成包含 Pascal 内核的 cu126 构建（CPU-only 可跳过）
python -m pip install --force-reinstall --no-deps --index-url https://download.pytorch.org/whl/cu126 `
  "torch==2.11.0+cu126" "torchvision==0.26.0+cu126"

# 3. 给 MinerU 3.4.0 加 VLM dtype 覆盖开关（幂等；不设时行为仍为 auto）
python .\tools\apply_mineru_vlm_dtype_patch.py

# 4. 先检查环境，再启动（或运行 Release 中的 EXE）
.\.venv\Scripts\python.exe .\pdf_converter_gui.py
.\.venv\Scripts\python.exe .\pdf_converter_gui.py --diagnose .\gpu_diagnostics.json
```

第一次运行会下载 MinerU 模型；本机已有模型缓存时会直接复用。`--diagnose` 的 JSON 中应有
`"cuda_ready": true`、`"diagnosis": "CUDA 可用：…"`、`"vlm_dtype_patch_applied": true`。
导出的 EXE 与源码启动走同一套探测/设备选择逻辑。

### 构建与测试

```powershell
python -m pip install -r .\requirements-dev.txt
python -m unittest discover -s .\tests -v        # 19 个纯函数测试，不需要 GPU
python -m py_compile .\pdf_converter_gui.py
python -m PyInstaller --noconfirm --clean .\pdf_converter_gui.spec   # 输出 dist\pdf_converter_gui.exe
```

GitHub Actions 在 `windows-latest` 上运行同一组单元测试。GPU 端到端基准不在 CI 中运行
（没有 GPU runner；完整数据与复现命令见 [docs/BENCHMARK.md](docs/BENCHMARK.md)）。

## 仓库结构

```text
.
├─ pdf_converter_gui.py            # Tkinter GUI：设备探测/选择、子进程环境、转换编排
├─ pdf_converter_gui.spec          # PyInstaller onefile 构建
├─ tools/
│  ├─ apply_mineru_vlm_dtype_patch.py   # MINERU_VLM_DTYPE 本地补丁（幂等）
│  ├─ run_gui_conversion.py             # 无界面调用 GUI 真实转换路径（基准用）
│  ├─ microbench.py                      # CUDA / DirectML / CPU 算子微基准
│  └─ render_readme_assets.py            # 重新生成 docs/assets 的 SVG 图
├─ tests/test_gpu_support.py         # 19 个单元测试
├─ benchmark/results/                # 已脱敏的完整转换与算子实测汇总
├─ docs/
│  ├─ GPU_SUPPORT.md                 # 技术报告：驱动、PyTorch、dtype、核显探索
│  ├─ ENGINEERING_LOG.md             # 工程复盘：修改、理由与弯路
│  ├─ BENCHMARK.md                   # 基准条件、命令与口径
│  ├─ assets/                        # 横幅、实测图、真实 GUI 截图
│  └─ releases/                      # 发布说明
├─ third_party/MinerU-LICENSE.md     # 上游 MinerU 的许可证原文
├─ CHANGELOG.md / CONTRIBUTING.md / SECURITY.md / THIRD_PARTY_NOTICES.md
└─ requirements-dev.txt
```

## 隐私、边界与已知限制

- **只在本机实测**：i7-8565U + MX150 4 GB + 驱动 582.78 + MinerU 3.4.0 + torch 2.11.0+cu126。
  换显卡、驱动、MinerU/PyTorch 版本或 VLM/HTTP 后端，结果会变化；没有声称支持未验证的平台。
- **4 GB 显存很紧**：GPU 峰值占用曾到约 4005 / 4096 MiB。2 页样张可以完成，不代表长文档/多图/high effort
  都能完成；OOM 时可切到“仅 CPU”。
- **VLM dtype 是本地补丁**：升级或重装 MinerU 后要重跑 `tools/apply_mineru_vlm_dtype_patch.py`；
  若上游代码变化导致锚点不匹配，脚本会安全失败，需要人工适配。
- **不收集任何数据**：GUI 本身只调用本地 `mineru` 并读写用户选择的 PDF 目录；模型下载发生在
  MinerU 第一次运行时。测试 PDF、本机绝对路径日志、驱动安装包、虚拟环境和 EXE 均不进源码树。
- **核显路线未接入**：Intel UHD 620 + DirectML 实测更慢；MinerU 4.x 的 ONNX DirectML 是另一条
  值得将来评估的路线，不是本仓库已实现的功能。
- **上游项目**：MinerU 是 Opendatalab 的独立开源项目，本仓库是社区增强，不代表上游官方支持。

## 许可证与致谢

- 本仓库的原创代码（GUI 改造、工具、测试、文档与图表）采用 **MIT**，见 [LICENSE](LICENSE)。
- MinerU 及其衍生片段遵循 **MinerU Open Source License（Apache 2.0 + 附加条款）**，原文与适用说明
  见 [third_party/MinerU-LICENSE.md](third_party/MinerU-LICENSE.md) 与
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
- 感谢 [MinerU](https://github.com/opendatalab/MinerU)、[PyTorch](https://pytorch.org/)、
  [Microsoft DirectML](https://github.com/microsoft/DirectML) 与所有开源维护者。

<a href="docs/ENGINEERING_LOG.md"><b>下一步：读完整的工程复盘 →</b></a>
