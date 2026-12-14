"""为已安装的 MinerU 3.4.0 增加 MINERU_VLM_DTYPE 环境变量支持。

背景：mineru/backend/vlm/vlm_analyze.py 固定用 {"dtype": "auto"} 加载
Qwen2-VL。MinerU2.5-Pro 的 config.json 是 bfloat16，Pascal（如 MX150，
算力 6.1）没有原生 bf16，会明显拖慢 VLM 阶段。补丁允许 GUI 传入
MINERU_VLM_DTYPE=float16，且在未设置时保持原来的 auto 行为。

用法（在项目 .venv 的 Python 上运行）：
    .venv\\Scripts\\python.exe tools\\apply_mineru_vlm_dtype_patch.py
重复运行是幂等的；原始文件备份在同目录的 vlm_analyze.py.orig。
"""

import importlib.util
import shutil
from pathlib import Path

OLD = '''                    device = get_device()
                    model = Qwen2VLForConditionalGeneration.from_pretrained(
                        model_path,
                        device_map={"": device},
                        **{dtype_key: "auto"},  # type: ignore
                    )
'''

NEW = '''                    # 本地补丁：支持通过环境变量覆盖 VLM 权重 dtype。
                    # Pascal 等不支持原生 bfloat16 的老显卡用 float16，
                    # 避免 transformers 以 bf16 自动加载后走低效仿真路径。
                    requested_dtype = os.getenv("MINERU_VLM_DTYPE", "auto").strip().lower() or "auto"
                    if requested_dtype not in ("auto", "float16", "bfloat16", "float32"):
                        logger.warning(
                            f"Invalid MINERU_VLM_DTYPE={requested_dtype!r}, fallback to auto")
                        requested_dtype = "auto"
                    device = get_device()
                    model = Qwen2VLForConditionalGeneration.from_pretrained(
                        model_path,
                        device_map={"": device},
                        **{dtype_key: requested_dtype},  # type: ignore
                    )
                    logger.info(
                        f"VLM dtype={requested_dtype} (MINERU_VLM_DTYPE), device={device}")
'''


def main() -> int:
    spec = importlib.util.find_spec("mineru")
    if spec is None or spec.origin is None:
        raise SystemExit("mineru is not installed in this Python environment")
    target = Path(spec.origin).parent / "backend" / "vlm" / "vlm_analyze.py"
    src = target.read_text(encoding="utf-8")
    if "MINERU_VLM_DTYPE" in src:
        print(f"already patched: {target}")
        return 0
    if OLD not in src:
        raise SystemExit(
            "未找到预期代码块（MinerU 版本可能不同）；未修改任何文件。\n"
            f"目标: {target}")
    backup = target.with_suffix(".py.orig")
    if not backup.exists():
        shutil.copy2(target, backup)
        print(f"backup: {backup}")
    target.write_text(src.replace(OLD, NEW, 1), encoding="utf-8")
    print(f"patched: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
