# 工程复盘：让 4 GB 显存的 MX150 真正跑起 MinerU VLM

> 一句话：最终让这台机器变快的，不是把 `MINERU_DEVICE_MODE` 改成 `cuda` 而已，而是让**驱动、PyTorch 内核、GUI 进程环境、VLM dtype** 四层同时对齐。

测试机器是一台 2018 年前后的轻薄本：Intel Core i7-8565U（4 核 8 线程，无 AVX512-BF16）、
16 GB 内存、**NVIDIA GeForce MX150 4 GB（Pascal，算力 6.1）** + Intel UHD Graphics 620 核显。
软件栈是 Windows 11、MinerU 3.4.0、PyTorch 2.11 与 PyInstaller 打包的 Tkinter GUI。

## 1. 起点：GUI 明明检测到显卡，却只能用 CPU

原 GUI 会调用 `nvidia-smi` 并把显存显示在界面上，于是看起来“GPU 已经用了”。但实际现象是：

- `torch.cuda.is_available()` 为 `False`；
- PyTorch 的警告写着 `The NVIDIA driver on your system is too old (found version 10010)`；
- 驱动是 2019 年的 **425.54**，最多 CUDA 10.1；
- 环境里的 torch 是 **2.11.0+cu128**，本机 `torch.cuda.get_arch_list()` 为空；
- GUI 从未设置 `MINERU_DEVICE_MODE`，也从未真正检查过 CUDA 是否可用；
- 更隐蔽的是：PyInstaller 打包后 `__file__` 指向 `_MEIxxxx` 临时解包目录，`.venv` 查找失败，
  程序回退到 PATH 上一个**没有 torch 的 Python 3.12 目录**里的 `mineru.exe`，并非项目自己的 `.venv`。

**结论：`nvidia-smi` 能显示显卡，只证明硬件存在；它不能证明当前 torch 能用上 GPU。**
GUI 需要探测的是“当前 mineru 所在 Python 环境中的 `torch.cuda.is_available()`”。

这改成了三件事：在 GUI 中做真实 CUDA 探测；修复冻结后的路径发现；把设备选择显式传给
`mineru` 子进程。

## 2. 第一层：让软件栈具备 CUDA 能力

### 2.1 驱动：582.78（580 分支，仍支持 Pascal）

NVIDIA 582.78 是面向 Maxwell / Pascal / Volta 的安全更新分支，带 CUDA 13.0，仍支持 MX150，
并向下兼容 torch 的 CUDA 12.6 运行时。因此目标驱动定为 582.78。

### 2.2 PyTorch：必须用 cu126，而不是 cu128

MX150 是 Pascal（sm_61）。**PyTorch 2.11 的 cu128 构建不包含 Pascal/Maxwell 内核**，
cu130 同样不包含；`cu126` 构建仍带 `sm_50, sm_60, sm_61, sm_70, sm_75, sm_80, sm_86, sm_90`。
所以不是“装 CUDA 版 torch”就行，而是“装**包含 sm_61**的 CUDA 版 torch”。

安装的 wheel 约 2.6 GB；第一次 `pip` 下载在 1.1 GB 处连接中断（`IncompleteRead`），改用支持断点续传的
`curl` 重新下载并核对 SHA-256 与 PyTorch 索引一致，再从本地 wheel 重装
`torch 2.11.0+cu126` / `torchvision 0.26.0+cu126`。最终：

```text
torch 2.11.0+cu126
arch_list = ['sm_50', 'sm_60', 'sm_61', 'sm_70', 'sm_75', 'sm_80', 'sm_86', 'sm_90']
cuda.is_available() = True
NVIDIA GeForce MX150, capability (6, 1), 4095 MiB
```

## 3. 弯路实录

### 弯路 A：NVIDIA 安装器 `-clean` 留下“需要重启”的状态

第一次用官方安装包静默安装：

```text
setup.exe -s -clean -noreboot   -> 退出码 1
```

日志里是大量 `0x80070005 拒绝访问`（旧服务/驱动文件正在使用）；旧显示驱动被清理掉，
`nvidia-smi.exe` 和 `nvlddmkm.sys` 一度消失。第二次不带 `-clean` 再运行，得到：

```text
退出码 0xE4000020 —— NVIDIA Installer cannot continue. A system restart is required.
```

此时不能为了装驱动直接重启（会中断当前工作会话）。解决路线是：从官方 582.78 安装包中
用 7-Zip 解出 `Display.Driver`，改走 Windows PnP 安装，避开 NVIDIA 安装器的重启门。

### 弯路 B：`pnputil` 把新驱动绑定到了一个“幽灵 RTX 5090”

`pnputil /add-driver nv_dispi.inf /install` 成功注册了 `oem49.inf`，但 MX150 仍然是旧驱动。
枚举设备后才发现这台机器的设备树里残留着一个**断开的 RTX 5090 Laptop 幽灵设备**，
`nv_dispi.inf` 正好支持它；而真正在用的 MX150 需要的是系统里唯一的精确匹配：

```text
PCI\VEN_10DE&DEV_1D10&SUBSYS_10001A58
```

在 582.78 包里，只有 **`nvrzi.inf`** 含这个精确子系统 ID。另外，该 Windows 构建的
`pnputil` 没有 `/update-driver`；`/remove-device` 后再扫描又回绑到了已被删掉的旧 `oem149.inf`，
设备直接进入问题代码 32。最终正确的动作是：

```powershell
pnputil /add-driver C:\...\Display.Driver\nvrzi.inf /install
```

它把包里对应 `nvrzi.inf` 的驱动安装成了 `oem51.inf`：

```text
NVIDIA GeForce MX150
DriverVersion: 32.0.15.8278   (582.78)
Status: OK
nvidia-smi: Driver 582.78, CUDA 13.0, 4096 MiB
```

**没有重启**，驱动和 CUDA 立即工作。官方安装包与临时解压文件没有随仓库分发；完整命令与
日志说明留在 [GPU_SUPPORT.md](GPU_SUPPORT.md)。

### 弯路 C：CUDA 可用后，第一次 GPU 转换反而用了 714 秒

CUDA 通了，GUI 也显示绿色“CUDA 就绪”。用 GUI 的真实转换路径跑 2 页样张（`hybrid-engine`、
medium effort、`transformers` 本地 VLM、batch=1），耗时 **714.41 秒**，其中 VLM `Predict`
就占 **653.75 秒**。而 GPU 显存峰值逼近 4096 MiB 上限，GPU 利用率长期 100%。

继续追配置才发现，`MinerU2.5-Pro-2605-1.2B` 模型卡片的 `config.json` 是：

```json
"dtype": "bfloat16"
```

MinerU 3.4 的 `Qwen2VLForConditionalGeneration.from_pretrained(..., dtype="auto")`
会照单全收。**Pascal 没有原生 bfloat16 加速**。在 MX150 上做 4096² 矩阵乘的 dtype 探针：

| dtype | 单次秒数 | TFLOPS |
|---|---:|---:|
| fp32 | 0.1349 | 1.02 |
| fp16 | 0.1316 | 1.04 |
| bf16 | **0.2361** | **0.58** |

bf16 比 fp16/fp32 慢约 1.8×。再看 CPU 侧：同一 bf16 矩阵乘在 i7-8565U 上**超过 2 分钟仍未完成**，
而换成 fp32 后整条 CPU 链路 349.57 秒完成。也就是说，**这个默认的 bf16 不仅拖慢 GPU，
也让“CPU 模式”慢到不合理**。

### 解决方案：给 MinerU 加一个 VLM dtype 覆盖开关

给 `.venv` 中 MinerU 3.4.0 的 `mineru/backend/vlm/vlm_analyze.py` 打了一个很小的本地补丁：
支持 `MINERU_VLM_DTYPE=auto|float16|bfloat16|float32`，默认仍 `auto`；补丁脚本幂等可重放：

```powershell
.\.venv\Scripts\python.exe .\tools\apply_mineru_vlm_dtype_patch.py
```

GUI 的自动策略：

| 推理设备 | VLM dtype | 理由 |
|---|---|---|
| CPU | `float32` | 消费级 CPU 未必有 AVX512-BF16，bf16 仿真代价过高 |
| CUDA 算力 < 8.0（Pascal/Maxwell/Volta） | `float16` | 没有原生 bf16；fp16 权重体积与 bf16 相同且更快 |
| 更新的 CUDA 显卡 | 不覆盖，`auto` | 保留原厂 bf16 路径 |
| 未打补丁的 MinerU | 环境变量被忽略，行为回退为原 `auto` | 不引入破坏性依赖 |

同一台 MX150、同一份 PDF、同一个后端，只改 dtype：

- 总时长 **714.41 s → 211.56 s（3.38×）**
- VLM `Predict` **653.75 s → 162.14 s**
- 生成的 Markdown 与 bf16 版本**字节完全一致**（SHA-256 前 16 位 `aa7021207cf8052f`），5 张图片哈希一致。

### 弯路 D：固定 15 分钟超时会误杀还没跑完的 GPU 任务

第一次 GPU 运行 714 秒，离原 GUI 的 900 秒超时只差 186 秒；CPU bf16 更是根本跑不完。
即使经过 dtype 优化，长文档也可能超过 15 分钟。因此把单文件超时放宽到
`CONVERSION_TIMEOUT_SECONDS = 7200`（2 小时），仍可手动取消。

## 4. 分支探索：核显到底能不能加速？

Intel UHD 620 没有 CUDA。我们单独建了一个隔离环境，安装 `torch-directml 0.2.5.dev240914` +
`torch 2.4.1+cpu`，验证 DirectML 是否能作为核显路线：

- DirectML 枚举到两个设备：`0 = NVIDIA GeForce MX150`，`1 = Intel UHD Graphics 620`；
- 两者都正确执行了 2048² 矩阵乘与 3×3 卷积，最大数值误差在 `1e-5` 量级；
- 但 UHD 620 的速度是：矩阵乘 **182.70 ms**、卷积 **155.10 ms**，比同一环境的 CPU
  （106.31 ms / 31.69 ms）分别慢 **1.72× / 4.90×**。

结论：**能跑 ≠ 能加速**。在这台 Gen9 核显 + 2019 年 Intel 驱动上，DirectML 反而更慢，
所以没有把它接入 GUI。MinerU 4.x 的 Windows 基础包支持 ONNX DirectML 作为更完整的
Intel GPU 路线，但需要一次主版本迁移；本机微基准也没有显示这台老核显值得这么做。

## 5. 优化结果总览

完整转换（2 页样张，单次）：

| 配置 | 总时长 | VLM `Predict` | 相对调优 CPU |
|---|---:|---:|---:|
| CPU float32 | 349.57 s | 295.25 s | 1.00× |
| GPU bf16（默认 auto） | 714.41 s | 653.75 s | 0.49×（比 CPU 还慢） |
| **GPU float16（最终策略）** | **211.56 s** | **162.14 s** | **1.65×** |

算子微基准（float32，4 CPU 线程）：

| 后端 | 矩阵乘 ms | 卷积 ms |
|---|---:|---:|
| CPU i7-8565U（torch 2.11） | 80.35 | 34.73 |
| CUDA MX150（torch 2.11） | **18.73** | **8.69** |
| DirectML MX150（torch 2.4.1） | 36.17 | 42.15 |
| DirectML Intel UHD 620 | 182.70 | 155.10 |

CUDA MX150 相对 CPU 的矩阵乘/卷积约为 4.29× / 4.00×；GPU 整链路受 VLM 解码与启动/加载开销
影响，端到端为 1.65×。

## 6. 工程化与可观测性

- `pdf_converter_gui.exe --diagnose out.json`：不启动界面即可输出 mineru/Python 路径、
  `nvidia-smi` 信息、torch CUDA 探测、诊断结论以及 `vlm_dtype_patch_applied`。
- 19 个单元测试覆盖：nvidia-smi 解析、并发建议、旧驱动诊断、子进程环境、冻结路径查找、
  dtype 补丁检测；在当前环境全部通过。
- GUI 的状态栏、日志和设备下拉框都明确了“自动/CUDA/仅 CPU”的行为；选择 CUDA 但不可用时
  会拒绝启动并解释原因，而不是静默改用 CPU。
- 基准与报告全部可追溯到 `benchmark/results/*.json`；生成的 SVG 图表可用
  `tools/render_readme_assets.py` 重新绘制。

## 7. 边界与下一步

- 当前结果只在这台 i7-8565U + MX150 4 GB + 582.78 驱动 + MinerU 3.4.0 上实测；
  换驱动、换 torch、换 MinerU 版本或换文档后，数值会变化。
- 4 GB 显存低于 MinerU 对本地 pipeline/hybrid 的常规推荐值，本报告只证明这 2 页样张可以完成；
  长文档/多图/高 effort 可能 OOM（此时可切到“仅 CPU”）。
- VLM dtype 补丁落在 `.venv` 的 site-packages；升级或重装 MinerU 后需要重打
  `tools/apply_mineru_vlm_dtype_patch.py`。如果补丁锚点不存在，脚本会安全失败。
- 没被验证过的东西没有写成支持：多 GPU、Linux/macOS、AMD ROCm、MinerU 4.x、HTTP/VLM 远程后端。
- 最值得向上游提交的改进是：MinerU 支持 `MINERU_VLM_DTYPE`（或按 GPU 算力自动选择 VLM dtype），
  以及在 GUI/CLI 侧提供 `--device` 和真实 CUDA 可用性诊断。本次以本地补丁和独立仓库形式落地。

## 8. 一手资料在哪里

- [GPU_SUPPORT.md](GPU_SUPPORT.md)：驱动/PyTorch/补丁、逐项实测、核显探索与回退说明
- [BENCHMARK.md](BENCHMARK.md)：硬件/软件条件、样张、命令与结果文件
- [`benchmark/results/conversion.json`](../benchmark/results/conversion.json)、
  [`benchmark/results/microbench.json`](../benchmark/results/microbench.json)
- [`pdf_converter_gui.py`](../pdf_converter_gui.py)、[`tools/`](../tools)、[`tests/`](../tests)
