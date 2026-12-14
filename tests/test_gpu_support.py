"""GPU 支持的纯函数单元测试（不启动 GUI、不加载模型）。"""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pdf_converter_gui as gui


class NvidiaSmiParsingTests(unittest.TestCase):
    def test_parse_first_gpu(self):
        text = (
            "GeForce MX150, 4096, 68, 4028, 425.54\n"
            "GeForce RTX 4090, 24564, 100, 24464, 582.78\n"
        )
        info = gui._parse_nvidia_smi(text)
        self.assertEqual(info["name"], "GeForce MX150")
        self.assertEqual(info["mem_dedicated_mb"], 4096)
        self.assertEqual(info["mem_used_mb"], 68)
        self.assertEqual(info["mem_free_mb"], 4028)
        self.assertEqual(info["driver_version"], "425.54")

    def test_parse_garbage_returns_none(self):
        self.assertIsNone(gui._parse_nvidia_smi(""))
        self.assertIsNone(gui._parse_nvidia_smi("No devices were found"))
        # 只有三个字段（旧版 GUI 的查询格式）不应再被当成合法结果
        self.assertIsNone(gui._parse_nvidia_smi("GeForce MX150, 4096, 68"))


class ConcurrencyTests(unittest.TestCase):
    def test_cpu_default(self):
        self.assertEqual(gui._suggest_concurrency(None)[0], 2)

    def test_gpu_present_but_cuda_unavailable_stays_cpu_default(self):
        info = {"name": "GeForce MX150", "mem_dedicated_mb": 4096,
                "mem_used_mb": 68, "driver_version": "425.54"}
        suggested, _, desc = gui._suggest_concurrency(info, cuda_ready=False)
        self.assertEqual(suggested, 2)
        self.assertIn("CPU", desc)

    def test_4gb_cuda_suggests_one_worker(self):
        info = {"name": "GeForce MX150", "mem_dedicated_mb": 4096,
                "mem_used_mb": 68, "driver_version": "582.78"}
        suggested, per_process, _ = gui._suggest_concurrency(
            info, cuda_ready=True)
        self.assertEqual(suggested, 1)
        self.assertEqual(per_process, 6500)

    def test_large_gpu_uses_free_memory(self):
        # 24GB 卡已占用 4GB：可用 = 24576 - 4096 - 2048 = 18432 → 2 个进程
        info = {"name": "RTX 3090", "mem_dedicated_mb": 24576,
                "mem_used_mb": 4096, "driver_version": "582.78"}
        suggested, _, _ = gui._suggest_concurrency(info, cuda_ready=True)
        self.assertEqual(suggested, 2)


class DiagnosisTests(unittest.TestCase):
    def test_old_driver_message(self):
        gpu = {"name": "GeForce MX150", "driver_version": "425.54"}
        probe = {
            "ok": True, "cuda_available": False,
            "torch_version": "2.11.0+cu128", "torch_cuda": "12.8",
            "arch_list": [],
            "stderr": "UserWarning: CUDA initialization: The NVIDIA driver "
                      "on your system is too old (found version 10010).",
        }
        msg = gui._diagnose_cuda(gpu, probe)
        self.assertIn("425.54", msg)
        self.assertIn("过旧", msg)

    def test_cuda_ready_message(self):
        gpu = {"name": "GeForce MX150", "driver_version": "582.78"}
        probe = {
            "ok": True, "cuda_available": True,
            "devices": [{"name": "GeForce MX150", "capability": "6.1",
                         "total_memory_mb": 4095}],
        }
        self.assertIn("CUDA 可用", gui._diagnose_cuda(gpu, probe))
        status = gui._gpu_status_text(gpu, probe, suggested=1)
        self.assertIn("CUDA 就绪", status)
        self.assertIn("6.1", status)

    def test_no_gpu_message(self):
        probe = {"ok": True, "cuda_available": False, "torch_cuda": "12.6",
                 "stderr": ""}
        self.assertIn("未检测到 NVIDIA", gui._diagnose_cuda(None, probe))

    def test_probe_missing_python(self):
        probe = gui._probe_gpu_environment(None)
        self.assertFalse(probe["ok"])
        self.assertIn("Python", probe["error"])


class ChildEnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.base = {
            "PATH": r"C:\Windows",
            "MINERU_DEVICE_MODE": "cuda",
            "MINERU_LMDEPLOY_DEVICE": "cuda",
            "MINERU_VLM_DTYPE": "bfloat16",
        }

    def test_cuda_env(self):
        env = gui._build_child_env(self.base, gui.DEVICE_CUDA, cuda_index=2)
        self.assertEqual(env["MINERU_DEVICE_MODE"], "cuda")
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "2")
        self.assertEqual(env["MINERU_LMDEPLOY_DEVICE"], "cuda")
        self.assertNotIn("MINERU_VLM_DTYPE", env)
        self.assertEqual(env["PYTHONUTF8"], "1")
        self.assertEqual(env["PYTHONIOENCODING"], "utf-8")
        # 不修改调用者的环境
        self.assertEqual(self.base["MINERU_DEVICE_MODE"], "cuda")
        self.assertNotIn("CUDA_VISIBLE_DEVICES", self.base)

    def test_cpu_env_overrides_inherited_cuda_settings(self):
        env = gui._build_child_env(self.base, gui.DEVICE_CPU)
        self.assertEqual(env["MINERU_DEVICE_MODE"], "cpu")
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
        self.assertNotIn("MINERU_LMDEPLOY_DEVICE", env)
        self.assertNotIn("MINERU_VLM_DTYPE", env)

    def test_old_gpu_vlm_dtype_override(self):
        env = gui._build_child_env(
            self.base, gui.DEVICE_CUDA, cuda_index=0, vlm_dtype="float16")
        self.assertEqual(env["MINERU_VLM_DTYPE"], "float16")

    def test_device_labels_are_unique(self):
        self.assertEqual(len(set(gui.DEVICE_LABELS.values())), 3)
        for mode, label in gui.DEVICE_LABELS.items():
            self.assertEqual(gui.DEVICE_MODES_BY_LABEL[label], mode)


class PathDiscoveryTests(unittest.TestCase):
    def test_frozen_dist_exe_finds_project_venv(self):
        """模拟 PyInstaller：EXE 在 dist/，.venv 在上一级项目根目录。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dist = root / "dist"
            dist.mkdir()
            mineru = root / ".venv" / "Scripts" / "mineru.exe"
            mineru.parent.mkdir(parents=True)
            mineru.write_bytes(b"")
            with mock.patch.object(gui.shutil, "which", return_value=None):
                found = gui._find_mineru(dist)
            self.assertEqual(Path(found).resolve(), mineru.resolve())

    def test_nearest_venv_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            dist = Path(tmp) / "app" / "dist"
            dist.mkdir(parents=True)
            near = dist / ".venv" / "Scripts" / "mineru.exe"
            near.parent.mkdir(parents=True)
            near.write_bytes(b"")
            far = dist.parent / ".venv" / "Scripts" / "mineru.exe"
            far.parent.mkdir(parents=True)
            far.write_bytes(b"")
            with mock.patch.object(gui.shutil, "which", return_value=None):
                self.assertEqual(
                    Path(gui._find_mineru(dist)).resolve(), near.resolve())

    def test_python_for_mineru_is_sibling_interpreter(self):
        with tempfile.TemporaryDirectory() as tmp:
            scripts = Path(tmp) / "Scripts"
            scripts.mkdir()
            mineru = scripts / "mineru.exe"
            python = scripts / "python.exe"
            mineru.write_bytes(b"")
            python.write_bytes(b"")
            self.assertEqual(
                Path(gui._find_python_for_mineru(str(mineru))).resolve(),
                python.resolve())

    def test_python_missing_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            scripts = Path(tmp) / "Scripts"
            scripts.mkdir()
            mineru = scripts / "mineru.exe"
            mineru.write_bytes(b"")
            # 冻结场景没有可用于兜底的 sys.executable（它是 EXE 本身）
            with mock.patch.object(gui.sys, "frozen", True, create=True):
                self.assertIsNone(gui._find_python_for_mineru(str(mineru)))

    def test_detects_vlm_dtype_patch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            python = root / "Scripts" / "python.exe"
            python.parent.mkdir(parents=True)
            python.write_bytes(b"")
            target = (root / "Lib" / "site-packages" / "mineru"
                      / "backend" / "vlm" / "vlm_analyze.py")
            target.parent.mkdir(parents=True)
            target.write_text("original", encoding="utf-8")
            self.assertFalse(gui._vlm_dtype_patch_applied(str(python)))
            target.write_text("MINERU_VLM_DTYPE", encoding="utf-8")
            self.assertTrue(gui._vlm_dtype_patch_applied(str(python)))
            self.assertFalse(gui._vlm_dtype_patch_applied(None))


if __name__ == "__main__":
    unittest.main()
