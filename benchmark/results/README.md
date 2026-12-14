# 基准结果

这里只保留可公开、已脱敏的汇总数据：

| 文件 | 内容 |
|---|---|
| `conversion.json` | 2 页样张的 CPU float32、GPU bf16 auto、GPU float16 三次完整转换耗时、Markdown 哈希和一致性结论 |
| `microbench.json` | float32 矩阵乘 / 卷积微基准，以及 MX150 上 fp32/fp16/bf16 的 dtype 探针 |

原始运行日志没有提交：它们包含本机绝对路径、进程号和临时输出；测试用 PDF 是第三方产品手册，也不随仓库分发。
测得的完整数值都可在 `conversion.json` 和 `microbench.json` 里追溯。

复现命令与硬件/软件条件见：
- [docs/BENCHMARK.md](../../docs/BENCHMARK.md)
- [docs/GPU_SUPPORT.md](../../docs/GPU_SUPPORT.md)

> 时间是特定硬件、驱动、PyTorch 构建、MinerU 版本和文档内容下的单次实测值，不是跨机器的性能承诺。
