#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MinerU PDF to Markdown Converter GUI
一键将 PDF 转换为 Markdown 的图形界面工具
支持并发转换、自动 GPU 资源检测与分配
"""

import concurrent.futures
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path


# ═══════════════════════════════════════════════════════════════════════════════
#  资源检测
# ═══════════════════════════════════════════════════════════════════════════════

# 推理设备模式（写入子进程的 MINERU_DEVICE_MODE，见 mineru/utils/config_reader.py）
DEVICE_AUTO = "auto"
DEVICE_CUDA = "cuda"
DEVICE_CPU = "cpu"
DEVICE_LABELS = {
    DEVICE_AUTO: "自动（优先 NVIDIA 独显）",
    DEVICE_CUDA: "NVIDIA 独显（CUDA）",
    DEVICE_CPU: "仅 CPU（不使用 GPU）",
}
DEVICE_MODES_BY_LABEL = {label: mode for mode, label in DEVICE_LABELS.items()}

# 在 mineru 所在环境的 Python 中执行，返回真实 PyTorch CUDA 状态。
# 仅用 nvidia-smi 判断是不够的：驱动版本、PyTorch CUDA 构建和显卡算力
# 三者任一不匹配，torch.cuda.is_available() 都会是 False。
_GPU_PROBE_CODE = r"""
import json
import sys

info = {"ok": False, "python": sys.executable}
try:
    import torch

    info["torch_version"] = getattr(torch, "__version__", "")
    info["torch_cuda"] = getattr(torch.version, "cuda", None) or ""
    try:
        info["arch_list"] = list(torch.cuda.get_arch_list())
    except Exception as exc:
        info["arch_list"] = []
        info["arch_error"] = str(exc)
    info["cuda_available"] = bool(torch.cuda.is_available())
    info["device_count"] = 0
    devices = []
    if info["cuda_available"]:
        count = int(torch.cuda.device_count())
        info["device_count"] = count
        for i in range(count):
            p = torch.cuda.get_device_properties(i)
            devices.append({
                "index": i,
                "name": p.name,
                "capability": f"{p.major}.{p.minor}",
                "total_memory_mb": int(p.total_memory / (1024 * 1024)),
            })
    info["devices"] = devices
    info["ok"] = True
except Exception as exc:
    info["error"] = f"{type(exc).__name__}: {exc}"
print("@@GPU_PROBE@@" + json.dumps(info, ensure_ascii=False))
"""


def _app_dir() -> Path:
    """源码运行时为脚本目录；PyInstaller onefile 运行时为 EXE 所在目录。

    冻结后 __file__ 位于临时解包目录 _MEIxxxx 中，不能用它定位 .venv。
    """
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _parse_nvidia_smi(text: str) -> dict | None:
    """解析 nvidia-smi --query-gpu 的 CSV 输出（取第一块 GPU）。"""
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5 or not parts[1].isdigit():
            continue
        return {
            "name": parts[0],
            "mem_dedicated_mb": int(parts[1]),
            "mem_used_mb": int(parts[2]),
            "mem_free_mb": int(parts[3]),
            "driver_version": parts[4],
        }
    return None


def _query_nvidia_smi() -> dict | None:
    """通过 nvidia-smi 查询 GPU/驱动信息；只说明硬件存在，不代表 CUDA 可用。"""
    try:
        r = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if r.returncode != 0:
            return None
        return _parse_nvidia_smi(r.stdout)
    except Exception:
        return None


def _suggest_concurrency(
    gpu_info: dict | None,
    default: int = 2,
    cuda_ready: bool = False,
) -> tuple[int, int, str]:
    """
    根据「CUDA 是否真的可用」和显存信息建议并行数（并发 = 独立 mineru 进程数）。
    返回 (suggested, per_process_mb, reason)。
    """
    if gpu_info is None or not cuda_ready:
        reason = "未启用 CUDA（使用 CPU）" if gpu_info is None else "CUDA 不可用（使用 CPU）"
        return default, 0, f"{reason}，建议并行数 {default}"

    total = int(gpu_info.get("mem_dedicated_mb") or 0)
    if total <= 0:
        return default, 0, f"未读取到显存信息，建议并行数 {default}"
    used = int(gpu_info.get("mem_used_mb") or 0)

    # 每个 mineru 实例估算显存用量（留有余量，使用 6500 MB ≈ 6.35 GB）
    PER_PROCESS_MB = 6500
    # 为系统和其他程序保留 2 GB
    RESERVED_MB = 2048

    # 用「空闲显存」而不是总显存计算，避免忽略其他程序已占用的部分
    available = max(0, total - used - RESERVED_MB)
    suggested = max(1, min(8, available // PER_PROCESS_MB))

    desc = (f"{gpu_info['name']}（CUDA）| "
            f"显存 {_fmt_mb(used)}/{_fmt_mb(total)} | "
            f"每进程 ≈ {_fmt_mb(PER_PROCESS_MB)} | "
            f"建议并行 {suggested}")
    return suggested, PER_PROCESS_MB, desc


def _diagnose_cuda(gpu_info: dict | None, probe: dict | None) -> str:
    """把 nvidia-smi 信息与 PyTorch 探测结果合并成一条人类可读的结论。"""
    if probe is None:
        return "正在检测 CUDA…"
    if not probe.get("ok"):
        return f"PyTorch 环境探测失败：{probe.get('error') or '未知错误'}"
    if probe.get("cuda_available"):
        devices = probe.get("devices") or []
        name = devices[0]["name"] if devices else (gpu_info or {}).get("name", "NVIDIA GPU")
        return f"CUDA 可用：{name}"
    if gpu_info is None:
        return "未检测到 NVIDIA 显卡（nvidia-smi 无输出）"

    driver = gpu_info.get("driver_version", "未知")
    torch_cuda = probe.get("torch_cuda") or "未知"
    stderr = (probe.get("stderr") or "").lower()
    if "too old" in stderr or "driver" in stderr:
        return (f"NVIDIA 驱动 {driver} 过旧，无法满足 PyTorch 的 CUDA {torch_cuda} 运行时；"
                "请更新 NVIDIA 驱动后重试")
    if "no kernel image" in stderr or "not compiled" in stderr:
        return (f"PyTorch 构建不含该显卡架构的内核（torch CUDA {torch_cuda}，"
                f"arch={probe.get('arch_list') or '未知'}）；请换用包含该算力的 PyTorch 构建")
    return (f"检测到 {gpu_info.get('name', 'NVIDIA GPU')}，但 PyTorch 无法启用 CUDA"
            f"（torch {probe.get('torch_version') or '未知'} / CUDA {torch_cuda}）；"
            "请检查驱动与 PyTorch 构建是否匹配")


def _gpu_status_text(
    gpu_info: dict | None,
    probe: dict | None,
    suggested: int = 2,
) -> str:
    """设置栏里的一行 GPU 状态（详细信息写入日志）。"""
    if probe is None:
        return "GPU 检测中…"
    if probe.get("ok") and probe.get("cuda_available"):
        devices = probe.get("devices") or []
        if devices:
            dev = devices[0]
            driver = (gpu_info or {}).get("driver_version", "未知")
            return (f"CUDA 就绪：{dev['name']} | {dev['total_memory_mb']} MB | "
                    f"计算能力 {dev['capability']} | 驱动 {driver} | 建议并行 {suggested}")
    if gpu_info:
        driver = gpu_info.get("driver_version", "未知")
        torch_cuda = probe.get("torch_cuda") or "未知"
        return f"⚠ {gpu_info.get('name', 'NVIDIA GPU')} 未启用 CUDA（驱动 {driver} / PyTorch CUDA {torch_cuda}）"
    return "未检测到可用 CUDA GPU；将使用 CPU"


def _find_python_for_mineru(mineru_exe: str) -> str | None:
    """找到启动 mineru 的同一虚拟环境的 Python，用于 CUDA 探测。"""
    exe = Path(mineru_exe)
    if exe.is_file():
        for name in ("python.exe", "python"):
            candidate = exe.parent / name
            if candidate.is_file():
                return str(candidate)
    if not getattr(sys, "frozen", False):
        current = Path(sys.executable)
        if current.is_file():
            return str(current)
    return None


def _probe_gpu_environment(python_exe: str | None) -> dict:
    """在 mineru 的 Python 环境里检查 torch.cuda 是否真的可用（不修改全局环境）。"""
    if not python_exe:
        return {"ok": False, "error": "找不到 mineru 所在环境的 Python 解释器"}
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        r = subprocess.run(
            [python_exe, "-c", _GPU_PROBE_CODE],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=90,
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception as exc:
        return {"ok": False, "error": f"运行 GPU 探测失败：{exc}"}

    for line in r.stdout.splitlines():
        if line.startswith("@@GPU_PROBE@@"):
            try:
                info = json.loads(line[len("@@GPU_PROBE@@"):])
            except json.JSONDecodeError as exc:
                return {"ok": False, "error": f"GPU 探测输出解析失败：{exc}"}
            if not info.get("cuda_available"):
                # torch 的 CUDA 初始化警告都写到 stderr（如 "driver ... too old"）
                info["stderr"] = (r.stderr or "")[-2000:]
            return info
    detail = (r.stderr or r.stdout or "").strip()[-500:]
    return {"ok": False, "error": f"GPU 探测没有输出（退出码 {r.returncode}）：{detail}"}


def _vlm_dtype_patch_applied(python_exe: str | None) -> bool:
    """检查 mineru 环境是否已应用 MINERU_VLM_DTYPE 本地补丁。"""
    if not python_exe:
        return False
    try:
        site = Path(python_exe).resolve().parent.parent / "Lib" / "site-packages"
        target = site / "mineru" / "backend" / "vlm" / "vlm_analyze.py"
        return (target.is_file()
                and "MINERU_VLM_DTYPE" in target.read_text(encoding="utf-8", errors="ignore"))
    except OSError:
        return False


def _build_child_env(
    base_env: dict[str, str],
    device: str,
    cuda_index: int = 0,
    vlm_dtype: str | None = None,
) -> dict[str, str]:
    """构造 mineru 子进程环境：显式指定推理设备，避免静默回退 CPU。"""
    env = dict(base_env)
    env.pop("MINERU_DEVICE_MODE", None)
    env.pop("MINERU_LMDEPLOY_DEVICE", None)
    env.pop("MINERU_VLM_DTYPE", None)
    # 让子进程日志稳定为 UTF-8，父进程按 UTF-8 读取
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    if device == DEVICE_CUDA:
        env["MINERU_DEVICE_MODE"] = "cuda"
        env["CUDA_VISIBLE_DEVICES"] = str(int(cuda_index))
        env["MINERU_LMDEPLOY_DEVICE"] = "cuda"
    else:
        env["MINERU_DEVICE_MODE"] = "cpu"
        env["CUDA_VISIBLE_DEVICES"] = ""
    if vlm_dtype:
        env["MINERU_VLM_DTYPE"] = vlm_dtype
    return env


def _fmt_mb(mb: int) -> str:
    if mb >= 1024:
        return f"{mb / 1024:.1f} GB"
    return f"{mb} MB"


def _fmt_size(size: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def _fmt_duration(sec: float) -> str:
    """把秒数格式化为易读的用时，如 12s / 1m05s / 2h03m。"""
    sec = int(sec)
    if sec < 60:
        return f"{sec}s"
    m, s = divmod(sec, 60)
    if m < 60:
        return f"{m}m{s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m"


# ═══════════════════════════════════════════════════════════════════════════════
#  MinerU 路径 & 输出探测
# ═══════════════════════════════════════════════════════════════════════════════

def _find_mineru(start_dir: Path | str | None = None) -> str:
    """依次从项目 venv（含上级目录）、PATH、常见位置查找 mineru。

    冻结后的 EXE 位于 dist/，而 .venv 在项目根目录；因此必须从 EXE 所在目录
    向上找，不能用 __file__（它在 PyInstaller 临时解包目录里）。
    """
    base = Path(start_dir).resolve() if start_dir else _app_dir()
    for root in [base, *list(base.parents)[:3]]:
        candidates = [
            root / ".venv" / "Scripts" / "mineru.exe",
            root / ".venv" / "bin" / "mineru",
            root / ".venv" / "Scripts" / "mineru",
        ]
        for c in candidates:
            if c.is_file():
                return str(c)

    which = shutil.which("mineru")
    if which:
        return which

    win_candidates = [
        Path(os.environ.get("LOCALAPPDATA", ""))
        / "Programs" / "Python" / "Python312" / "Scripts" / "mineru.exe",
        Path(os.environ.get("APPDATA", ""))
        / "Python" / "Scripts" / "mineru.exe",
    ]
    for c in win_candidates:
        if c.is_file():
            return str(c)

    return "mineru"


def _detect_output_backend(output_dir: Path, stem: str) -> str | None:
    """扫描 mineru 可能输出的子目录名，返回第一个存在的后端目录。"""
    for candidate in ("hybrid_auto", "auto", "vlm", "office"):
        if (output_dir / stem / candidate).is_dir():
            return candidate
    return None


# ═══════════════════════════════════════════════════════════════════════════════
#  主应用
# ═══════════════════════════════════════════════════════════════════════════════

class PdfConverterApp:
    DEFAULT_BACKEND = "hybrid-engine"
    # 单个 PDF 的最长等待时间。GPU 4GB 小显存 + hybrid VLM 处理 2 页样张已约 12 分钟，
    # 原 15 分钟固定超时会让较长文档在 GPU 上也被误杀；改为 2 小时，仍可随时手动取消。
    CONVERSION_TIMEOUT_SECONDS = 7200

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("MinerU PDF → Markdown 转换工具")
        self.root.geometry("940x680")
        self.root.minsize(740, 520)

        # ── 状态变量 ──
        self.pdf_paths: list[str] = []
        self.converting = False
        self.cancel_requested = False
        self._mineru_exe = _find_mineru()
        self._python_exe = _find_python_for_mineru(self._mineru_exe)
        self._log_queue: queue.Queue[str] = queue.Queue()

        # 并发控制
        self._active_processes: list[subprocess.Popen] = []
        self._processes_lock = threading.Lock()

        # 任务状态跟踪（key = PDF 路径）
        self._task_state: dict[str, str] = {}
        self._task_start: dict[str, float] = {}
        self._task_done: dict[str, float] = {}
        self._item_id_by_path: dict[str, str] = {}

        # GPU 检测：nvidia-smi 只说明硬件存在；PyTorch 探测在后台线程完成
        self._gpu_info = _query_nvidia_smi()
        self._cuda_probe: dict | None = None
        self._cuda_ready = False
        self._cuda_capability = ""
        self._probe_inflight = False
        self._cuda_device_index = 0
        self._active_device = DEVICE_CPU
        self._active_cuda_index = 0
        self._active_vlm_dtype: str | None = None
        suggested, _, gpu_desc = _suggest_concurrency(
            self._gpu_info, cuda_ready=False)

        self._build_ui(suggested, gpu_desc)
        self._check_mineru()
        self._poll_log_queue()
        self._tick()
        self.root.after(150, self._start_gpu_probe)

    # ── UI 构建 ──────────────────────────────────────────────────────────

    def _build_ui(self, suggested: int, gpu_desc: str) -> None:
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(2, weight=1)

        # ── 顶部：操作按钮 ──
        toolbar = ttk.Frame(self.root, padding=(8, 6, 8, 0))
        toolbar.grid(row=0, column=0, sticky="ew")
        toolbar.columnconfigure(5, weight=1)

        ttk.Button(toolbar, text="📄 添加文件",
                   command=self._add_files).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(toolbar, text="📁 添加文件夹",
                   command=self._add_folder).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(toolbar, text="🗑 移除选中",
                   command=self._remove_selected).pack(side=tk.LEFT,
                                                       padx=(0, 4))
        ttk.Button(toolbar, text="清空列表",
                   command=self._clear_list).pack(side=tk.LEFT, padx=(0, 4))

        self._recursive_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(toolbar, text="递归子文件夹",
                        variable=self._recursive_var).pack(side=tk.LEFT,
                                                          padx=(12, 0))

        self._mineru_label = ttk.Label(
            toolbar,
            text=f"MinerU: {os.path.basename(self._mineru_exe)}",
            foreground="gray",
        )
        self._mineru_label.pack(side=tk.RIGHT, padx=(0, 4))

        # ── 资源与并行设置 ──
        settings_frame = ttk.Frame(self.root, padding=(8, 2, 8, 2))
        settings_frame.grid(row=1, column=0, sticky="ew")
        settings_frame.columnconfigure(0, weight=1)
        top_line = ttk.Frame(settings_frame)
        top_line.grid(row=0, column=0, sticky="ew")

        ttk.Label(top_line, text="并行数:").pack(side=tk.LEFT, padx=(0, 4))

        self._concurrency_var = tk.IntVar(value=suggested)
        self._concurrency_spin = ttk.Spinbox(
            top_line,
            from_=1,
            to=8,
            textvariable=self._concurrency_var,
            width=4,
            state="readonly",
        )
        self._concurrency_spin.pack(side=tk.LEFT, padx=(0, 8))

        ttk.Label(top_line, text="推理设备:").pack(side=tk.LEFT, padx=(4, 4))
        self._device_var = tk.StringVar(value=DEVICE_LABELS[DEVICE_AUTO])
        self._device_combo = ttk.Combobox(
            top_line,
            textvariable=self._device_var,
            values=list(DEVICE_LABELS.values()),
            state="readonly",
            width=24,
        )
        self._device_combo.pack(side=tk.LEFT, padx=(0, 8))
        self._device_combo.bind("<<ComboboxSelected>>", self._on_device_changed)

        self._refresh_gpu_btn = ttk.Button(
            top_line, text="⟳ 刷新 GPU 信息",
            command=self._refresh_gpu_info, width=14,
        )
        self._refresh_gpu_btn.pack(side=tk.LEFT)

        self._gpu_label = ttk.Label(settings_frame, text=gpu_desc,
                                    foreground="#666")
        self._gpu_label.grid(row=1, column=0, sticky="w", pady=(2, 0))

        # ── PDF 列表 ──
        list_frame = ttk.LabelFrame(self.root, text="待转换的 PDF 文件",
                                    padding=(4, 2))
        list_frame.grid(row=2, column=0, sticky="nsew", padx=8, pady=(4, 0))
        self.root.rowconfigure(2, weight=1)
        list_frame.columnconfigure(0, weight=1)
        list_frame.rowconfigure(0, weight=1)

        columns = ("#1", "#2", "#3", "#4", "#5")
        self._tree = ttk.Treeview(list_frame, columns=columns,
                                  show="headings", selectmode="extended")
        self._tree.heading("#1", text="文件名")
        self._tree.heading("#2", text="路径")
        self._tree.heading("#3", text="大小")
        self._tree.heading("#4", text="状态")
        self._tree.heading("#5", text="用时")
        self._tree.column("#1", width=200, minwidth=120)
        self._tree.column("#3", width=90, minwidth=70, anchor="e")
        self._tree.column("#4", width=96, minwidth=80, anchor="w")
        self._tree.column("#5", width=80, minwidth=64, anchor="e")

        vsb = ttk.Scrollbar(list_frame, orient=tk.VERTICAL,
                            command=self._tree.yview)
        self._tree.configure(yscrollcommand=vsb.set)
        self._tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")

        self._tree.bind("<Delete>", lambda e: self._remove_selected())
        self._tree.bind("<ButtonRelease-1>", self._on_tree_click)

        # ── 底部：进度 + 控制 ──
        bottom = ttk.Frame(self.root, padding=(8, 4, 8, 8))
        bottom.grid(row=4, column=0, sticky="ew")
        bottom.columnconfigure(1, weight=1)

        self._progress = ttk.Progressbar(bottom, mode="determinate")
        self._progress.grid(row=0, column=0, columnspan=4, sticky="ew",
                            pady=(0, 4))

        self._status_var = tk.StringVar(value="就绪")
        ttk.Label(bottom, textvariable=self._status_var).grid(
            row=1, column=0, columnspan=4, sticky="w", pady=(0, 2))

        self._running_var = tk.StringVar(value="")
        ttk.Label(bottom, textvariable=self._running_var,
                  foreground="#b06a00").grid(
            row=2, column=0, columnspan=4, sticky="w", pady=(0, 4))

        self._convert_btn = ttk.Button(bottom, text="🚀 开始转换",
                                       command=self._start_conversion)
        self._convert_btn.grid(row=3, column=0, sticky="w")

        self._open_log_btn = ttk.Button(bottom, text="导出日志",
                                        command=self._export_log,
                                        state=tk.DISABLED)
        self._open_log_btn.grid(row=3, column=1, sticky="w", padx=(8, 0))

        # ── 日志区域 ──
        log_frame = ttk.LabelFrame(self.root, text="日志", padding=(4, 2))
        log_frame.grid(row=3, column=0, sticky="nsew", padx=8, pady=(4, 2))
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)

        self._log_text = tk.Text(log_frame, height=7, wrap=tk.WORD,
                                 state=tk.DISABLED, fg="#555",
                                 font=("Consolas", 9))
        log_scroll = ttk.Scrollbar(log_frame, orient=tk.VERTICAL,
                                   command=self._log_text.yview)
        self._log_text.configure(yscrollcommand=log_scroll.set)
        self._log_text.grid(row=0, column=0, sticky="nsew")
        log_scroll.grid(row=0, column=1, sticky="ns")

    # ── 右键菜单 ────────────────────────────────────────────────────────

    def _on_tree_click(self, event):
        """Treeview 右键弹出菜单。"""
        sel = self._tree.selection()
        if not sel:
            return
        # 只当鼠标在选中行上才弹出菜单
        region = self._tree.identify_region(event.x, event.y)
        if region != "cell" and region != "tree":
            return

    # ── MinerU / GPU ───────────────────────────────────────────────────

    def _check_mineru(self) -> None:
        try:
            r = subprocess.run([self._mineru_exe, "--help"],
                               capture_output=True, text=True, timeout=15,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            ok = r.returncode == 0
        except Exception:
            ok = False
        if not ok:
            msg = "未找到 mineru，请确认已正确安装： pip install mineru"
            messagebox.showwarning("MinerU 未找到", msg)
            self._log(f"[警告] {msg}")
            self._status_var.set("⚠ mineru 未就绪")
        else:
            self._log(f"MinerU: {self._mineru_exe}")
            self._log(f"Python: {self._python_exe or '未找到 mineru 所在环境的解释器'}")

    def _start_gpu_probe(self) -> None:
        """后台重新探测 nvidia-smi 与 PyTorch CUDA，避免阻塞 UI。"""
        if self._probe_inflight:
            return
        self._probe_inflight = True
        self._refresh_gpu_btn.configure(state=tk.DISABLED)
        self._gpu_label.configure(text="GPU 检测中…（检查驱动与 PyTorch CUDA）",
                                  foreground="#666")

        def work() -> None:
            gpu_info = _query_nvidia_smi()
            probe = _probe_gpu_environment(self._python_exe)
            self.root.after(0, self._apply_gpu_probe, gpu_info, probe)

        threading.Thread(target=work, daemon=True).start()

    def _refresh_gpu_info(self) -> None:
        self._log("正在刷新 GPU 信息…")
        self._start_gpu_probe()

    def _apply_gpu_probe(self, gpu_info: dict | None, probe: dict) -> None:
        self._probe_inflight = False
        self._gpu_info = gpu_info
        self._cuda_probe = probe
        self._cuda_ready = bool(
            probe.get("ok")
            and probe.get("cuda_available")
            and probe.get("device_count", 0) > 0
        )
        devices = probe.get("devices") or []
        self._cuda_device_index = int(devices[0].get("index", 0)) if devices else 0
        self._cuda_capability = (
            str(devices[0].get("capability", "")).strip() if devices else "")
        self._apply_device_suggestion()
        self._refresh_gpu_btn.configure(state=tk.NORMAL)

        if self._cuda_ready:
            dev = devices[0]
            self._log(
                f"CUDA 已就绪：torch {probe.get('torch_version')} "
                f"(CUDA {probe.get('torch_cuda')}) | {dev.get('name')} | "
                f"计算能力 {dev.get('capability')} | "
                f"显存 {dev.get('total_memory_mb')} MB | "
                f"驱动 {(gpu_info or {}).get('driver_version', '未知')}"
            )
        else:
            reason = _diagnose_cuda(gpu_info, probe)
            self._log(f"[GPU] CUDA 不可用：{reason}")
            if gpu_info:
                self._log("  将使用 CPU 推理；修复驱动/环境后点『刷新 GPU 信息』重新检测。")
            else:
                self._log("  将使用 CPU 推理（未检测到 NVIDIA 显卡）。")

    def _selected_device_mode(self) -> str:
        return DEVICE_MODES_BY_LABEL.get(self._device_var.get(), DEVICE_AUTO)

    def _effective_device_mode(self) -> str:
        """自动：CUDA 真的可用才用独显；否则诚实回退 CPU。"""
        mode = self._selected_device_mode()
        if mode == DEVICE_CPU:
            return DEVICE_CPU
        if self._cuda_ready:
            return DEVICE_CUDA
        return DEVICE_CPU

    def _apply_device_suggestion(self) -> None:
        """刷新状态栏和（未转换时的）推荐并行数。"""
        mode = self._selected_device_mode()
        gpu_suggested, _, _ = _suggest_concurrency(
            self._gpu_info, default=2, cuda_ready=self._cuda_ready)
        use_cuda = self._cuda_ready and mode in (DEVICE_AUTO, DEVICE_CUDA)
        suggested = gpu_suggested if use_cuda else 2

        if self._cuda_ready:
            color = "#1a7f37"
        elif self._gpu_info:
            color = "#b06a00"
        else:
            color = "#666"
        self._gpu_label.configure(
            text=_gpu_status_text(self._gpu_info, self._cuda_probe, gpu_suggested),
            foreground=color,
        )
        if not self.converting:
            self._concurrency_var.set(suggested)

    def _on_device_changed(self, _event=None) -> None:
        mode = self._selected_device_mode()
        self._apply_device_suggestion()
        if mode == DEVICE_CUDA and not self._cuda_ready:
            self._log("[GPU] 已选择 NVIDIA CUDA，但 CUDA 当前不可用；"
                      "开始转换前请先修复驱动/环境，或改选『自动』/『仅 CPU』。")
        elif mode == DEVICE_CPU:
            self._log("推理设备已切换为：仅 CPU")
        elif mode == DEVICE_CUDA:
            self._log("推理设备已切换为：NVIDIA 独显（CUDA）")
        else:
            self._log("推理设备已切换为：自动（CUDA 可用时优先独显）")

    # ── 日志 ───────────────────────────────────────────────────────────

    def _log(self, msg: str) -> None:
        self._log_queue.put(msg)

    def _poll_log_queue(self) -> None:
        while True:
            try:
                msg = self._log_queue.get_nowait()
            except queue.Empty:
                break
            self._log_text.configure(state=tk.NORMAL)
            self._log_text.insert(tk.END, msg + "\n")
            self._log_text.see(tk.END)
            self._log_text.configure(state=tk.DISABLED)
        self.root.after(200, self._poll_log_queue)

    def _export_log(self) -> None:
        path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text", "*.txt"), ("All", "*.*")],
        )
        if not path:
            return
        Path(path).write_text(self._log_text.get("1.0", tk.END).strip(),
                              encoding="utf-8")

    # ── 文件添加 ───────────────────────────────────────────────────────

    def _add_files(self) -> None:
        files = filedialog.askopenfilenames(
            title="选择 PDF 文件",
            filetypes=[("PDF 文件", "*.pdf"), ("所有文件", "*.*")],
        )
        if not files:
            return
        added = 0
        for f in files:
            if f not in self.pdf_paths:
                self.pdf_paths.append(f)
                added += 1
        if added:
            self._refresh_list()
            self._log(f"添加了 {added} 个文件")

    def _add_folder(self) -> None:
        folder = filedialog.askdirectory(title="选择文件夹")
        if not folder:
            return
        recursive = self._recursive_var.get()
        found = self._find_pdfs(folder, recursive=recursive)
        if not found:
            messagebox.showinfo("提示", "该文件夹中未找到 PDF 文件")
            return
        added = 0
        for f in found:
            if f not in self.pdf_paths:
                self.pdf_paths.append(f)
                added += 1
        if added:
            self._refresh_list()
            self._log(f"从文件夹添加了 {added} 个 PDF 文件")

    def _find_pdfs(self, folder: str, recursive: bool = True) -> list[str]:
        folder = Path(folder)
        if not folder.is_dir():
            return []
        pattern = "**/*.pdf" if recursive else "*.pdf"
        return sorted(str(p) for p in folder.glob(pattern) if p.is_file())

    def _remove_selected(self) -> None:
        sel = self._tree.selection()
        if not sel:
            return
        indices = {int(self._tree.item(i)["tags"][0]) for i in sel}
        self.pdf_paths = [p for i, p in enumerate(self.pdf_paths)
                          if i not in indices]
        self._refresh_list()
        self._log(f"移除了 {len(sel)} 个文件")

    def _clear_list(self) -> None:
        if not self.pdf_paths:
            return
        if messagebox.askyesno("清空列表", "确定要清空所有文件吗？"):
            self.pdf_paths.clear()
            self._refresh_list()
            self._log("列表已清空")

    def _refresh_list(self) -> None:
        for item in self._tree.get_children():
            self._tree.delete(item)
        self._item_id_by_path.clear()
        for i, path in enumerate(self.pdf_paths):
            p = Path(path)
            size = p.stat().st_size if p.is_file() else 0
            status = self._status_icon(self._task_state.get(path, ""))
            elapsed = self._elapsed_display(path)
            item = self._tree.insert(
                "", tk.END,
                values=(p.name, str(p.parent), _fmt_size(size),
                        status, elapsed),
                tags=(i,),
            )
            self._item_id_by_path[path] = item

    # ── 转换流程（并发） ───────────────────────────────────────────────

    def _start_conversion(self) -> None:
        if not self.pdf_paths:
            messagebox.showinfo("提示", "请先添加要转换的 PDF 文件")
            return

        # 点击取消
        if self.converting:
            self.cancel_requested = True
            self._convert_btn.configure(text="⏳ 正在取消...", state=tk.DISABLED)
            self._kill_all_processes()
            return

        # 推理设备必须在启动前确定；选择了 CUDA 但实际不可用时拒绝静默回退
        requested = self._selected_device_mode()
        if self._probe_inflight and requested in (DEVICE_AUTO, DEVICE_CUDA):
            messagebox.showinfo("GPU 检测中",
                                "正在检测显卡驱动与 PyTorch CUDA，请稍等几秒后再点击开始转换。")
            return
        if requested == DEVICE_CUDA and not self._cuda_ready:
            reason = _diagnose_cuda(self._gpu_info, self._cuda_probe)
            self._log(f"[GPU] 无法启动 CUDA 转换：{reason}")
            messagebox.showwarning(
                "CUDA 不可用",
                f"当前无法使用 NVIDIA 独显加速：\n{reason}\n\n"
                "请更新 NVIDIA 驱动并重新安装匹配的 PyTorch CUDA 构建，"
                "然后点『刷新 GPU 信息』；也可以把推理设备改选为『仅 CPU』。",
            )
            return
        self._active_device = self._effective_device_mode()
        self._active_cuda_index = self._cuda_device_index
        # bfloat16 在 Pascal（算力 6.x）等老显卡上没有原生加速；
        # 已打本地补丁的 MinerU 会读取 MINERU_VLM_DTYPE 覆盖 auto/bf16。
        # CPU 无 AVX512-BF16 时 bf16 仿真也极慢，因此 CPU 统一用 float32。
        self._active_vlm_dtype = "float32" if self._active_device == DEVICE_CPU else None
        if self._active_device == DEVICE_CUDA and self._cuda_capability:
            try:
                capability_major = int(self._cuda_capability.split(".", 1)[0])
            except ValueError:
                capability_major = 0
            if 0 < capability_major < 8:
                self._active_vlm_dtype = "float16"

        # 开始转换
        self.converting = True
        self.cancel_requested = False
        self._convert_btn.configure(text="⏹ 取消")
        self._open_log_btn.configure(state=tk.DISABLED)
        self._device_combo.configure(state=tk.DISABLED)
        self._refresh_gpu_btn.configure(state=tk.DISABLED)

        concurrency = self._concurrency_var.get()
        total = len(self.pdf_paths)
        self._progress["value"] = 0
        self._progress["maximum"] = total

        # 初始化每个文件的状态
        self._task_state.clear()
        self._task_start.clear()
        self._task_done.clear()
        for path in self.pdf_paths:
            self._set_task_state(path, "排队中")
        self._reconcile_task_ui()

        self._log("=" * 50)
        self._log(f"开始转换，共 {total} 个文件，并行数 {concurrency}")
        self._log(f"MinerU: {self._mineru_exe}")
        self._log(f"后端: {self.DEFAULT_BACKEND}")
        if self._active_device == DEVICE_CUDA:
            self._log(f"推理设备: NVIDIA CUDA (MINERU_DEVICE_MODE=cuda, "
                      f"CUDA_VISIBLE_DEVICES={self._active_cuda_index})")
            self._log(f"VLM dtype: {self._active_vlm_dtype or '自动（MINERU_VLM_DTYPE 未覆盖）'}")
        else:
            self._log("推理设备: CPU (MINERU_DEVICE_MODE=cpu)")
            self._log(f"VLM dtype: {self._active_vlm_dtype or '自动'}")
            if requested == DEVICE_CUDA:
                self._log(f"[GPU] 仍不可用：{_diagnose_cuda(self._gpu_info, self._cuda_probe)}")
        if self._gpu_info:
            self._log(f"GPU: {self._gpu_info['name']}  "
                      f"显存 {_fmt_mb(self._gpu_info['mem_used_mb'])}"
                      f"/{_fmt_mb(self._gpu_info['mem_dedicated_mb'])}  "
                      f"驱动 {self._gpu_info.get('driver_version', '未知')}")

        t = threading.Thread(target=self._convert_all, args=(concurrency,),
                             daemon=True)
        t.start()

    def _convert_all(self, max_workers: int) -> None:
        total = len(self.pdf_paths)
        completed = 0
        failed = 0
        cancelled = 0
        failures: list[tuple[str, str]] = []

        pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=max_workers
        )
        future_to_pdf = {}
        for pdf in self.pdf_paths:
            future = pool.submit(self._convert_one, pdf)
            future_to_pdf[future] = pdf

        try:
            for future in concurrent.futures.as_completed(future_to_pdf):
                if self.cancel_requested:
                    # 已经 kill 了进程，等待所有 future 完成再计数
                    self._log("── 正在等待正在进行的任务结束 ──")
                    break

                pdf = future_to_pdf[future]
                try:
                    ok, reason = future.result()
                    if ok:
                        completed += 1
                    else:
                        failed += 1
                        failures.append((Path(pdf).name, reason))
                        self._log(f"  ✗ {Path(pdf).name}: {reason}")
                except Exception as e:
                    failed += 1
                    failures.append((Path(pdf).name, str(e)))

                n_done = completed + failed
                self.root.after(0, self._set_status,
                                f"[{n_done}/{total}] "
                                f"✅ {completed}  ✗ {failed}")
                self.root.after(0, self._progress_step)
        finally:
            pool.shutdown(wait=False)
            self._cleanup_process_list()

            # 统计真正被取消的任务（未完成且不在处理中的）
            for future, pdf in future_to_pdf.items():
                if not future.done():
                    cancelled += 1
                    self._set_task_state(pdf, "取消")

            self.root.after(0, self._conversion_done,
                            completed, failed, cancelled, failures)

    def _convert_one(self, pdf_path: str) -> tuple[bool, str]:
        """在独立子进程中运行 mineru，提取 .md 及 images/ 到 PDF 旁边。"""
        self._set_task_state(pdf_path, "转换中")
        ok, reason = self._convert_one_inner(pdf_path)
        self._set_task_state(pdf_path, "完成" if ok else "失败")
        return ok, reason

    def _convert_one_inner(self, pdf_path: str) -> tuple[bool, str]:
        pdf = Path(pdf_path)
        if not pdf.is_file():
            return False, "文件不存在"
        parent = pdf.parent.resolve()
        stem = pdf.stem

        env = _build_child_env(
            os.environ, self._active_device, self._active_cuda_index,
            vlm_dtype=self._active_vlm_dtype)
        proc = subprocess.Popen(
            [
                self._mineru_exe,
                "-o", str(parent),
                "-p", str(pdf),
                "-b", self.DEFAULT_BACKEND,
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

        with self._processes_lock:
            self._active_processes.append(proc)

        self._log(f"  ▶ {pdf.name} (PID {proc.pid})")

        # 实时读取子进程输出（mineru 的 loguru/tqdm 进度写到 stderr）
        stderr_tail: list[str] = []
        stdout_tail: list[str] = []
        readers = [
            threading.Thread(target=self._read_stream,
                             args=(proc.stdout, pdf.name, stdout_tail),
                             daemon=True),
            threading.Thread(target=self._read_stream,
                             args=(proc.stderr, pdf.name, stderr_tail),
                             daemon=True),
        ]
        for rd in readers:
            rd.start()

        try:
            proc.wait(timeout=self.CONVERSION_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            self._join_readers(readers)
            return False, f"转换超时（>{self.CONVERSION_TIMEOUT_SECONDS // 60}分钟）"
        except Exception as e:
            proc.kill()
            proc.wait()
            self._join_readers(readers)
            return False, str(e)
        finally:
            with self._processes_lock:
                try:
                    self._active_processes.remove(proc)
                except ValueError:
                    pass

        self._join_readers(readers)

        if proc.returncode != 0:
            err = ("\n".join(stderr_tail).strip()
                   or "\n".join(stdout_tail).strip()
                   or f"退出码 {proc.returncode}")
            return False, err[:200]

        dir_name = _detect_output_backend(parent, stem)
        if dir_name is None:
            return False, "找不到 mineru 输出目录"
        output_dir = parent / stem / dir_name
        md_file = output_dir / f"{stem}.md"

        if not md_file.is_file():
            return False, "mineru 未输出 .md 文件"

        # ── 1. 移动 .md 到 PDF 旁边 ──
        dest_md = parent / f"{stem}.md"
        if dest_md.exists():
            counter = 1
            while True:
                dest_md = parent / f"{stem}_{counter}.md"
                if not dest_md.exists():
                    break
                counter += 1
        try:
            shutil.move(str(md_file), str(dest_md))
        except Exception as e:
            return False, f"移动 .md 失败: {e}"

        # ── 2. 移动 images/ 原样放到 PDF 旁边 ──
        src_images = output_dir / "images"
        dest_images = parent / "images"
        if src_images.is_dir():
            if dest_images.exists():
                for img in src_images.iterdir():
                    dst = dest_images / img.name
                    if not dst.exists():
                        shutil.move(str(img), str(dst))
                shutil.rmtree(str(src_images))
            else:
                shutil.move(str(src_images), str(dest_images))
            self._log(f"  📷 images/")

        # ── 3. 删除 mineru 创建的临时文件夹 ──
        try:
            shutil.rmtree(str(parent / stem))
        except Exception:
            pass

        elapsed = time.monotonic() - self._task_start.get(
            pdf_path, time.monotonic()
        )
        self._log(f"  ✅ {dest_md.name}（{_fmt_duration(elapsed)}）")
        return True, ""

    # ── 进程管理 ──────────────────────────────────────────────────────

    def _read_stream(self, pipe, label: str, sink: list[str]) -> None:
        """逐行读取子进程输出写入日志；tqdm 以 \r 刷新，只保留最新一段。"""
        try:
            for raw in iter(pipe.readline, ""):
                if not raw:
                    break
                line = raw.replace("\r\n", "\n").replace("\r", "\n").strip()
                if not line:
                    continue
                # tqdm 用 \r 在同一行反复刷新，只保留最后一次进度
                last = line.split("\n")[-1].strip()
                if not last:
                    continue
                if len(sink) < 40:
                    sink.append(last)
                self._log(f"  [{label}] {last}")
        except Exception:
            pass
        finally:
            try:
                pipe.close()
            except Exception:
                pass

    def _join_readers(self, readers: list[threading.Thread]) -> None:
        for rd in readers:
            rd.join(timeout=2)

    def _kill_all_processes(self) -> None:
        with self._processes_lock:
            for proc in self._active_processes:
                try:
                    proc.kill()
                except Exception:
                    pass

    def _cleanup_process_list(self) -> None:
        with self._processes_lock:
            self._active_processes.clear()

    # ── GUI 更新 ──────────────────────────────────────────────────────

    def _progress_step(self) -> None:
        self._progress["value"] += 1

    def _set_status(self, text: str) -> None:
        self._status_var.set(text)

    # ── 任务状态与用时 ────────────────────────────────────────────────

    _STATUS_ICONS = {
        "排队中": "● 排队中",
        "转换中": "▶ 转换中",
        "完成": "✅ 完成",
        "失败": "❌ 失败",
        "取消": "⏹ 取消",
    }

    def _status_icon(self, state: str) -> str:
        if not state:
            return ""
        return self._STATUS_ICONS.get(state, state)

    def _set_task_state(self, path: str, state: str) -> None:
        """从任意线程更新任务状态字典（UI 由主线程 _tick 周期刷新）。"""
        now = time.monotonic()
        if state == "转换中":
            self._task_start.setdefault(path, now)
        elif state in ("完成", "失败", "取消"):
            self._task_done[path] = now
        self._task_state[path] = state

    def _elapsed_display(self, path: str) -> str:
        state = self._task_state.get(path)
        start = self._task_start.get(path)
        if state == "转换中" and start is not None:
            return _fmt_duration(time.monotonic() - start)
        done = self._task_done.get(path)
        if state in ("完成", "失败", "取消") and start is not None and done is not None:
            return _fmt_duration(done - start)
        return ""

    def _reconcile_task_ui(self) -> None:
        """在主线程刷新每个文件的状态/用时列与‘转换中’摘要。"""
        now = time.monotonic()
        running: list[tuple[str, float]] = []
        for path, state in self._task_state.items():
            item = self._item_id_by_path.get(path)
            if item is not None and self._tree.exists(item):
                self._tree.set(item, "#4", self._status_icon(state))
                self._tree.set(item, "#5", self._elapsed_display(path))
            start = self._task_start.get(path)
            if state == "转换中" and start is not None:
                running.append((path, start))

        if running and self.converting:
            parts = [
                f"{Path(p).name}（{_fmt_duration(now - s)}）"
                for p, s in running
            ]
            self._running_var.set("转换中：" + "  ·  ".join(parts))
        else:
            self._running_var.set("")

    def _tick(self) -> None:
        """周期（500ms）刷新任务状态与用时。"""
        self._reconcile_task_ui()
        self.root.after(500, self._tick)

    def _conversion_done(self, successes: int, fails: int,
                         cancelled: int,
                         failures: list[tuple[str, str]]) -> None:
        self.converting = False
        self.cancel_requested = False

        parts = [f"✅ {successes}"]
        if fails:
            parts.append(f"✗ {fails}")
        if cancelled:
            parts.append(f"⏹ {cancelled} 已取消")
        summary = "转换完成：" + "  ".join(parts)
        self._log(summary)
        if failures:
            self._log("失败详情：")
            for name, reason in failures:
                self._log(f"  - {name}: {reason}")
        self._status_var.set(summary)
        self._running_var.set("")
        self._convert_btn.configure(text="🚀 开始转换", state=tk.NORMAL)
        self._open_log_btn.configure(state=tk.NORMAL)
        self._device_combo.configure(state="readonly")
        self._refresh_gpu_btn.configure(state=tk.NORMAL)
        self._apply_device_suggestion()

        if cancelled:
            messagebox.showinfo("完成", f"转换结束\n{summary}")
        elif fails == 0 and successes > 0:
            messagebox.showinfo("完成", summary)
        elif fails > 0:
            messagebox.showwarning("完成", summary)


# ═══════════════════════════════════════════════════════════════════════════════
#  入口
# ═══════════════════════════════════════════════════════════════════════════════

def _collect_diagnostics() -> dict:
    """汇总环境信息；由 `pdf_converter_gui.exe --diagnose report.json` 调用。"""
    mineru = _find_mineru()
    python_exe = _find_python_for_mineru(mineru)
    gpu_info = _query_nvidia_smi()
    probe = _probe_gpu_environment(python_exe)
    cuda_ready = bool(
        probe.get("ok")
        and probe.get("cuda_available")
        and probe.get("device_count", 0) > 0
    )
    report = {
        "app_dir": str(_app_dir()),
        "mineru": mineru,
        "python": python_exe,
        "mineru_version": "",
        "gpu": gpu_info,
        "probe": probe,
        "cuda_ready": cuda_ready,
        "diagnosis": _diagnose_cuda(gpu_info, probe),
        "recommended_device": DEVICE_CUDA if cuda_ready else DEVICE_CPU,
        "vlm_dtype_patch_applied": _vlm_dtype_patch_applied(python_exe),
    }
    if Path(mineru).is_file():
        try:
            r = subprocess.run(
                [mineru, "--version"], capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=30,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            report["mineru_version"] = (r.stdout or r.stderr).strip()
        except Exception as exc:
            report["mineru_version_error"] = str(exc)
    return report


def main() -> None:
    args = sys.argv[1:]
    if "--diagnose" in args:
        idx = args.index("--diagnose")
        out = (args[idx + 1] if idx + 1 < len(args) and not args[idx + 1].startswith("--")
               else str(_app_dir() / "gpu_diagnostics.json"))
        try:
            report = _collect_diagnostics()
        except Exception as exc:
            report = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        Path(out).write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    root = tk.Tk()
    for theme in ("vista", "clam", "alt"):
        try:
            ttk.Style().theme_use(theme)
            break
        except tk.TclError:
            continue
    PdfConverterApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
