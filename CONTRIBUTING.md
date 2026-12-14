# Contributing

欢迎报告问题、提交修正或补充实测数据。

## 开发流程

1. 先开 issue 说明设备/系统/MinerU 版本与复现步骤（模板已提供）。
2. Fork 仓库，在自己的分支修改；不要在提交中加入 `.venv/`、`.venv-directml/`、`dist/`、
   `build/`、模型文件、测试用第三方 PDF、驱动安装包或含本机路径的原始日志。
3. 运行纯函数单元测试：

   ```powershell
   python -m unittest discover -s .\tests -v
   python -m py_compile .\pdf_converter_gui.py
   ```

4. 如果改动涉及真实 GPU 性能，请附：
   - GPU 型号、显存、驱动、PyTorch 版本与 CUDA build（`--diagnose` 可提供）；
   - 使用的 MinerU 版本、后端/effort、VLM 引擎与 dtype；
   - PDF 页数/类型（不要上传受版权或私密 PDF）；
   - 修改前后耗时和生成输出的比较。
5. 功能变更请同步更新 README、`docs/` 和 `CHANGELOG.md`，并保持生成的图表可由
   `tools/render_readme_assets.py` 重现。

## 范围约定

- 本仓库针对 MinerU 3.4.0 的本地 pipeline / hybrid 引擎与 Windows GUI；
  跨平台、MinerU 4.x、远程 VLM 服务可以讨论，但不要在没有实测数据时声称支持。
- 不要为了“看起来支持 GPU”而静默回退或隐藏错误；如果 CUDA 构建与显卡不兼容，
  应给出可操作的诊断。
- 保持原有 API/行为可回退：未设置 `MINERU_VLM_DTYPE` 时，本地补丁应维持原 `auto` 行为。

## License

提交贡献即表示同意以 MIT 许可贡献原创代码；涉及 MinerU 衍生片段的内容仍遵循
[third_party/MinerU-LICENSE.md](third_party/MinerU-LICENSE.md)。
