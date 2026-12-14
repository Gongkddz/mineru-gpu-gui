# Third-party notices

本项目是独立社区项目，不是 Opendatalab / MinerU 官方发行版。原创部分适用根目录
[LICENSE](LICENSE)（MIT）；下面列出的上游项目、片段与依赖保留各自的权利和许可。

## MinerU

- 项目：**MinerU**（Opendatalab），<https://github.com/opendatalab/MinerU>
- 本仓库交互的版本：3.4.0（`mineru` Python 包）
- 许可证：**MinerU Open Source License** —— Apache License 2.0 加附加条款
  （商业门槛、在线服务署名、终止条款等）。原文复制在
  [third_party/MinerU-LICENSE.md](third_party/MinerU-LICENSE.md)。
- 本仓库的 `tools/apply_mineru_vlm_dtype_patch.py` 包含少量 MinerU
  `mineru/backend/vlm/vlm_analyze.py` 的上下文片段，并对该文件做运行时补丁；它不代替、
  也不重新分发 MinerU 完整源码或模型权重。使用本补丁和本仓库时仍需遵守 MinerU 许可证。
- 本仓库不分发 MinerU 模型权重（如 `MinerU2.5-Pro-2605-1.2B`）。模型由 MinerU 在首次运行时
  按上游方式下载，各自遵循模型卡片/上游条款。

## 运行与构建依赖（不随本仓库源码分发）

| 组件 | 用途 | 许可证 / 项目 |
|---|---|---|
| PyTorch | CUDA/CPU 推理 | BSD-3-Clause · <https://github.com/pytorch/pytorch> |
| torch-directml | 仅用于核显探索实验 | MIT · <https://github.com/microsoft/DirectML> |
| Hugging Face Transformers | VLM 加载 | Apache-2.0 · <https://github.com/huggingface/transformers> |
| PyInstaller | 打包 GUI EXE | GPL-2.0 with bootloader exception · <https://pyinstaller.org> |
| Tcl/Tk | GUI 工具包 | BSD-style · <https://www.tcl.tk> |
| NVIDIA 驱动 / CUDA 工具包 | GPU 运行时 | NVIDIA 专有条款，不随本仓库分发 |

`benchmark/results/` 中的数值是本机实测；不包含第三方 PDF、模型权重或生成文档。

## 图标 / 图像

`docs/assets/` 下的横幅和基准图为仓库内脚本或手写 SVG 生成，使用 MIT 许可；
`docs/assets/gui-cuda-ready.png` 是本仓库 GUI 的真实截图，同样适用 MIT。
