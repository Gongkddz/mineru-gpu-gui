"""无界面调用 GUI 的真实转换路径，用于 GPU/CPU 基准测试。

复用 pdf_converter_gui.PdfConverterApp._convert_one_inner：
  * 相同的 mineru 可执行文件定位逻辑
  * 相同的 MINERU_DEVICE_MODE 子进程环境
  * 相同的输出移动与清理逻辑
只把 Tk 日志/任务状态替换为文件日志。
"""

import argparse
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pdf_converter_gui as gui


def make_headless_app(
    device: str, cuda_index: int, log_sink, vlm_dtype: str | None = None,
) -> gui.PdfConverterApp:
    app = object.__new__(gui.PdfConverterApp)
    app._mineru_exe = gui._find_mineru()
    app._python_exe = gui._find_python_for_mineru(app._mineru_exe)
    app._active_device = device
    app._active_cuda_index = cuda_index
    app._active_vlm_dtype = vlm_dtype
    app._processes_lock = threading.Lock()
    app._active_processes = []
    app._task_state = {}
    app._task_start = {}
    app._task_done = {}
    app._log = log_sink
    return app


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True)
    parser.add_argument("--device", choices=[gui.DEVICE_CPU, gui.DEVICE_CUDA], required=True)
    parser.add_argument("--cuda-index", type=int, default=0)
    parser.add_argument("--vlm-dtype", choices=["float16", "bfloat16", "float32"], default=None)
    parser.add_argument("--log", default="")
    parser.add_argument("--result-json", default="")
    args = parser.parse_args()

    pdf = Path(args.pdf).resolve()
    log_path = Path(args.log) if args.log else pdf.parent / "conversion.log"

    def write_log(message: str) -> None:
        print(message, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(message + "\n")

    log_path.write_text("", encoding="utf-8")
    app = make_headless_app(args.device, args.cuda_index, write_log, args.vlm_dtype)
    started = time.perf_counter()
    ok, reason = app._convert_one(str(pdf))
    elapsed = time.perf_counter() - started

    result = {
        "ok": ok,
        "reason": reason,
        "seconds": round(elapsed, 2),
        "device": args.device,
        "vlm_dtype_override": args.vlm_dtype,
        "pdf": str(pdf),
        "mineru": app._mineru_exe,
    }
    if args.result_json:
        Path(args.result_json).write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
