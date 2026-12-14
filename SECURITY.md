# Security policy

## Reporting a vulnerability

请通过本仓库 GitHub 的 **Security → Report a vulnerability** 私下报告安全问题，
不要在公开 issue 里粘贴利用细节、私密 PDF 内容或本机路径/凭证。

这是一个本地 Windows 桌面工具：

- GUI 只启动本项目的 `.venv` 或 PATH 上的 `mineru`，并把用户选择的 PDF 路径传给子进程；
- 不包含遥测；应用本身不向外部服务器上传 PDF 或日志；
- MinerU 首次运行时会从模型源下载模型，这部分的网络行为由 MinerU 决定；
- 日志可能含本机路径；`--diagnose` 报告可能含显卡/驱动/路径信息，分享前请自行检查。

本项目没有获得上游 MinerU 的安全保证；涉及 MinerU 本身的漏洞也建议同时报告给
<https://github.com/opendatalab/MinerU> 的维护者。
