"""按后端运行矩阵乘与卷积微基准，用于对比 CPU / CUDA / DirectML。"""

import argparse
import json
import platform
import time


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["cpu", "cuda", "directml"], required=True)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--results", required=True)
    parser.add_argument("--matmul-size", type=int, default=2048)
    parser.add_argument("--matmul-iters", type=int, default=15)
    parser.add_argument("--conv-iters", type=int, default=6)
    args = parser.parse_args()

    import torch
    import torch.nn.functional as F

    torch.set_num_threads(4)
    device_text = "cpu"
    if args.backend == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA not available")
        device_text = f"cuda:{args.device_index}"
        device = torch.device(device_text)
        device_name = torch.cuda.get_device_name(args.device_index)
        torch.backends.cuda.matmul.allow_tf32 = True
    elif args.backend == "directml":
        import torch_directml as td

        device = td.device(args.device_index)
        device_text = f"privateuseone:{args.device_index}"
        device_name = td.device_name(args.device_index)
    else:
        device = torch.device("cpu")
        device_name = platform.processor()

    def sync() -> None:
        if args.backend == "cuda":
            torch.cuda.synchronize()
        elif args.backend == "directml":
            # 对最后一个结果做一次 D2H，确保队列中的全部 kernel 完成
            torch.ones(1, device=device).cpu()

    def bench(repeats: int, run) -> float:
        # DirectML 的 conv2d 在 inference_mode 下会报
        # "Cannot set version_counter for inference tensor"，用 no_grad 替代
        with torch.no_grad():
            for _ in range(2):
                run()
            sync()
            started = time.perf_counter()
            for _ in range(repeats):
                run()
            sync()
        return (time.perf_counter() - started) / repeats

    results = {
        "backend": args.backend,
        "device": device_text,
        "device_name": device_name,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cpu_threads": torch.get_num_threads(),
    }

    n = args.matmul_size
    a = torch.randn(n, n, device=device, dtype=torch.float32)
    b = torch.randn(n, n, device=device, dtype=torch.float32)
    matmul = bench(args.matmul_iters, lambda: a @ b)
    results["matmul"] = {"n": n, "iters": args.matmul_iters,
                          "seconds_per_iter": round(matmul, 6),
                          "gflops": round(2 * n ** 3 / matmul / 1e9, 2)}

    # Conv2d 是 MinerU 视觉模型里最常见的算子之一
    x = torch.randn(1, 3, 640, 640, device=device, dtype=torch.float32)
    w = torch.randn(64, 3, 3, 3, device=device, dtype=torch.float32)
    bias = torch.randn(64, device=device, dtype=torch.float32)
    conv = bench(args.conv_iters, lambda: F.conv2d(x, w, bias, padding=1))
    outputs = F.conv2d(x, w, bias, padding=1)
    results["conv2d"] = {
        "shape": "1x3x640x640 -> 1x64x640x640, k3",
        "iters": args.conv_iters,
        "seconds_per_iter": round(conv, 6),
    }

    # 数值校验：DML 结果应接近 CPU
    if args.backend != "cpu":
        ref = F.conv2d(x.cpu(), w.cpu(), bias.cpu(), padding=1)
        results["conv_max_abs_diff_vs_cpu_input"] = float(
            (outputs.cpu() - ref).abs().max())

    with open(args.results, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
