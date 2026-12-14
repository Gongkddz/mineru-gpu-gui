# Changelog

本项目遵循 [Semantic Versioning](https://semver.org/)；日期使用 UTC+8。

## [0.1.0] - 2026-12-15

首个公开版本：MinerU 3.4.0 GUI 的 Pascal / 旧 NVIDIA CUDA 加速与完整实测。

### Added

- GUI 后台 CUDA 探测（在 mineru 所在 Python 环境中执行 `torch.cuda` 检查）。
- “自动（优先 NVIDIA 独显）/ NVIDIA 独显（CUDA）/ 仅 CPU”设备选择。
- `--diagnose <json>` 无界面诊断；包含 mineru/Python 路径、`nvidia-smi`、torch CUDA 探测及
  `vlm_dtype_patch_applied` 状态。
- `MINERU_VLM_DTYPE` 本地补丁脚本与 GUI 自动 dtype 策略（CPU float32 / CUDA 算力<8 float16 /
  新显卡 auto）。
- `tools/microbench.py`（CUDA / DirectML / CPU 算子基准）与 `tools/run_gui_conversion.py`
  （复用 GUI 真实转换路径的无界面基准）。
- 19 个单元测试与 Windows GitHub Actions 工作流。
- `docs/GPU_SUPPORT.md`、`docs/ENGINEERING_LOG.md`、`docs/BENCHMARK.md` 与脱敏后的
  `benchmark/results/*.json`。
- 首版 GitHub Release：`pdf_converter_gui.exe` + `SHA256SUMS.txt`。

### Changed

- 修复 PyInstaller onefile 冻结后 `__file__` 指向临时目录、找不到项目 `.venv` 的问题；
  改为从 EXE 所在目录向上搜索。
- 子进程显式传入 `MINERU_DEVICE_MODE`、`CUDA_VISIBLE_DEVICES`；CPU 模式清空可见设备。
- 并行数建议改为按空闲显存估算（4 GB → 1 个进程）。
- 单文件超时从 15 分钟放宽到 2 小时（`CONVERSION_TIMEOUT_SECONDS = 7200`）。
- 子进程输出按 UTF-8 读取，PyInstaller 打包保持 `console=False`。

### Fixed

- 驱动 425.54 → 582.78；PyTorch `2.11.0+cu128` → `2.11.0+cu126`（补齐 Pascal `sm_61` 内核）。
- Pascal 上 bfloat16 VLM 默认加载造成的严重性能退化；CPU 上同理。
- 设备不可用时不再静默回退到 CPU，而是明确提示并提供诊断。

### Measured

- 2 页 PDF `hybrid-engine`：GPU bf16 **714.41 s** → GPU fp16 **211.56 s**（3.38×）；
  CPU float32 **349.57 s**；最终 GPU 相对调优 CPU 1.65×。
- 算子：CUDA MX150 vs CPU 矩阵乘 4.29×、卷积 4.00×；
  Intel UHD 620 DirectML 比 CPU 慢 1.72× / 4.90×，未接入。
- 详见 [docs/GPU_SUPPORT.md](docs/GPU_SUPPORT.md) 与 `benchmark/results/`。

[0.1.0]: https://github.com/Gongkddz/mineru-gpu-gui/releases/tag/v0.1.0
