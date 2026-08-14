"""Chatterbox Chinese TTS GUI application.

All ML dependencies (torch, chatterbox, torchaudio) are loaded lazily
so the GUI can start even when they are not installed. The user can then
use Detect Config / Auto Configure from the toolbar to set them up.
"""

import importlib
import os
import re
import subprocess
import sys
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk

# Local modules (pure Python, no ML deps)
from app_utils import (
    decide_device,
    get_dependency_status,
    get_python_command,
    get_required_torch_version,
    is_chatterbox_installed,
    is_torch_cuda_available,
)
from env_config import (
    find_best_mirrors,
    get_chatterbox_install_command,
    get_install_command,
    parse_pip_progress,
    run_pip_install,
)
from hw_detect import (
    detect_hardware,
    format_detection_report,
    resolve_pytorch_cuda_suffix,
)
from logger_config import get_logger
from portable_env import ensure_portable_dirs, setup_portable_env

# Redirect all downloads/caches into the project directory (self-contained
# layout). Must run before any ML library is imported.
setup_portable_env()
ensure_portable_dirs()

log = get_logger("gui")

# ---- Constants ----
OUTPUT_DIR = Path(__file__).parent / "temp_audio"
WINDOW_TITLE = "Chatterbox TTS - 中文"
WINDOW_SIZE = "780x560"
FONT_FAMILY = "Microsoft YaHei"

BTN_BG_NORMAL = "#2563EB"
BTN_BG_HOVER = "#1D4ED8"
BTN_BG_DISABLED = "#A0AEC0"
BTN_FG = "#FFFFFF"


def _missing_mic_dependencies() -> list[str]:
    """Return the names of optional mic dependencies that are not importable.

    ``audio_router`` and ``mic_player`` import successfully even when their
    heavy backends (sounddevice / voicemeeterlib / pycaw) are absent, because
    those imports are lazy. This helper probes the backends directly so the GUI
    can tell the user the real reason mic output is unavailable instead of
    misreporting "VoiceMeeter not installed".
    """
    missing = []
    for module in ("sounddevice", "voicemeeterlib", "pycaw"):
        try:
            importlib.import_module(module)
        except Exception:
            missing.append(module)
    return missing


class TTSApp:
    def __init__(self, root: tk.Tk):
        log.info("TTSApp.__init__ starting")
        self.root = root
        self.root.title(WINDOW_TITLE)
        self.root.geometry(WINDOW_SIZE)
        self.root.resizable(True, True)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.model = None
        self.model_device: str | None = None  # tracks actual device the model is on
        self.is_loading = False
        self.is_synthesizing = False
        self.current_device = tk.StringVar(value="cpu")
        self.cfg_weight = tk.DoubleVar(value=0.5)
        self.keep_audio = tk.BooleanVar(value=True)
        self.output_to_mic = tk.BooleanVar(value=False)
        self.mic_router = None
        self.mic_player = None

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        log.debug("output_dir=%s", OUTPUT_DIR)

        self._build_ui()
        log.debug("UI built")
        self._check_deps_and_load()
        log.info("TTSApp.__init__ complete")

    # ---- UI Construction ----

    def _build_ui(self):
        # ── Toolbar ──
        toolbar = ttk.Frame(self.root, padding=(10, 8))
        toolbar.pack(fill=tk.X)

        self.btn_detect = ttk.Button(toolbar, text="检测配置", command=self._on_detect)
        self.btn_detect.pack(side=tk.LEFT, padx=(0, 8))

        self.btn_configure = ttk.Button(toolbar, text="自动配置", command=self._on_auto_configure)
        self.btn_configure.pack(side=tk.LEFT, padx=(0, 16))

        ttk.Label(toolbar, text="设备：").pack(side=tk.LEFT, padx=(0, 4))
        self.device_combo = ttk.Combobox(
            toolbar, textvariable=self.current_device,
            values=["cpu", "cuda"], state="readonly", width=8
        )
        self.device_combo.pack(side=tk.LEFT)
        self.device_combo.bind("<<ComboboxSelected>>", self._on_device_switch)

        self.btn_mic = ttk.Button(
            toolbar, text="麦克风输出：关", command=self._on_toggle_mic
        )
        self.btn_mic.pack(side=tk.LEFT, padx=(16, 0))

        # Dependency status label
        self.dep_label = ttk.Label(toolbar, text="依赖：检查中...", foreground="gray")
        self.dep_label.pack(side=tk.RIGHT)

        # ── Status bar ──
        status_frame = ttk.Frame(self.root, padding=(10, 4))
        status_frame.pack(fill=tk.X)
        self.status_label = ttk.Label(status_frame, text="初始化中...", foreground="gray")
        self.status_label.pack(anchor=tk.W)
        self.progress = ttk.Progressbar(status_frame, mode="indeterminate")

        # ── History area ──
        history_frame = ttk.LabelFrame(self.root, text="历史记录", padding=(10, 5))
        history_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(5, 0))
        self.history_text = tk.Text(
            history_frame, height=12, wrap=tk.WORD, state=tk.DISABLED,
            font=(FONT_FAMILY, 10)
        )
        history_scroll = ttk.Scrollbar(history_frame, command=self.history_text.yview)
        self.history_text.configure(yscrollcommand=history_scroll.set)
        self.history_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        history_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        # ── Input area ──
        input_frame = ttk.LabelFrame(self.root, text="输入文本", padding=(10, 5))
        input_frame.pack(fill=tk.X, padx=10, pady=5, side=tk.BOTTOM)
        self.input_text = tk.Text(
            input_frame, height=4, wrap=tk.WORD,
            font=(FONT_FAMILY, 11)
        )
        self.input_text.pack(fill=tk.BOTH, expand=True)
        self.input_text.bind("<Return>", self._on_enter_key)
        self.input_text.bind("<Control-Return>", self._on_enter_key)

        # ── Send button + CFG weight control ──
        btn_frame = ttk.Frame(self.root, padding=(10, 0, 10, 10))
        btn_frame.pack(fill=tk.X, side=tk.BOTTOM)

        # Classifier-free guidance (cfg_weight) slider for voice quality control.
        cfg_frame = ttk.Frame(btn_frame)
        cfg_frame.pack(side=tk.LEFT)
        ttk.Label(cfg_frame, text="CFG 权重：").pack(side=tk.LEFT)
        self.cfg_weight_scale = ttk.Scale(
            cfg_frame, from_=0.0, to=1.0, variable=self.cfg_weight,
            orient=tk.HORIZONTAL, length=160,
            command=self._on_cfg_weight_change,
        )
        self.cfg_weight_scale.pack(side=tk.LEFT, padx=(6, 4))
        # Direct numeric entry, kept in sync with the slider in both directions.
        self.cfg_weight_entry_var = tk.StringVar(value="0.50")
        self.cfg_weight_entry = ttk.Spinbox(
            cfg_frame, from_=0.0, to=1.0, increment=0.05, width=6,
            textvariable=self.cfg_weight_entry_var,
            command=self._on_cfg_weight_entry,
        )
        self.cfg_weight_entry.pack(side=tk.LEFT, padx=(0, 4))
        self.cfg_weight_entry.bind("<Return>", self._on_cfg_weight_entry)
        self.cfg_weight_entry.bind("<FocusOut>", self._on_cfg_weight_entry)
        self.cfg_weight_label = ttk.Label(cfg_frame, text="0.50", width=5, anchor=tk.W)
        self.cfg_weight_label.pack(side=tk.LEFT)

        # Whether to keep each synthesized WAV, or delete it after playback.
        self.keep_audio_check = ttk.Checkbutton(
            btn_frame, text="保留音频文件", variable=self.keep_audio
        )
        self.keep_audio_check.pack(side=tk.LEFT, padx=(10, 0))

        self.send_btn = ttk.Button(
            btn_frame, text="发送", command=self._on_send, state=tk.DISABLED
        )
        self.send_btn.pack(side=tk.RIGHT, ipadx=20)

        self.input_text.focus_set()

    def _on_cfg_weight_change(self, value):
        try:
            v = float(value)
        except (TypeError, ValueError):
            return
        v = max(0.0, min(1.0, v))
        self.cfg_weight_label.config(text=f"{v:.2f}")
        self.cfg_weight_entry_var.set(f"{v:.2f}")

    def _on_cfg_weight_entry(self, event=None):
        raw = self.cfg_weight_entry_var.get().strip()
        try:
            v = float(raw)
        except (TypeError, ValueError):
            # Revert to the last valid value on non-numeric input.
            v = self.cfg_weight.get()
        v = max(0.0, min(1.0, v))
        self.cfg_weight.set(v)
        self.cfg_weight_label.config(text=f"{v:.2f}")
        self.cfg_weight_entry_var.set(f"{v:.2f}")

    # ---- Dependency Check & Model Loading ----

    def _check_deps_and_load(self):
        deps = get_dependency_status()
        torch_ok = deps["torch_installed"]
        cb_ok = deps["chatterbox_installed"]
        cuda_ok = deps["torch_cuda_avail"]
        log.info("deps: torch=%s chatterbox=%s cuda=%s", torch_ok, cb_ok, cuda_ok)

        if torch_ok and cb_ok:
            self.dep_label.configure(text="依赖：正常", foreground="green")
            self._detect_and_decide_device()
            self._load_model()
        elif torch_ok:
            self.dep_label.configure(text="依赖：缺少 chatterbox", foreground="orange")
            self._append_history("系统", "未找到 chatterbox。请安装：pip install -e .[mic]\n")
        else:
            self.dep_label.configure(text="依赖：缺少 torch", foreground="red")
            self._append_history("系统", "未安装 PyTorch。请点击「自动配置」进行设置。\n")

    def _detect_and_decide_device(self):
        """Detect GPU and set current_device."""
        try:
            import torch
            if torch.cuda.is_available():
                self.current_device.set("cuda")
                name = torch.cuda.get_device_name(0)
                log.info("device detected: cuda (%s)", name)
                self._append_history("系统", f"检测到 GPU：{name}\n")
            else:
                self.current_device.set("cpu")
                log.info("device detected: cpu (cuda not available)")
                self._append_history("系统", "未检测到 CUDA GPU，使用 CPU。\n")
        except ImportError:
            log.info("device detected: cpu (torch not installed)")
            self.current_device.set("cpu")

    def _load_model(self, callback=None):
        """Start background model loading thread."""
        if self.is_loading:
            log.warning("_load_model called but already loading — skipping")
            return
        self.is_loading = True
        device = self.current_device.get()
        log.info("_load_model: device=%s", device)
        self._set_ui_state(loading=True)

        def _worker():
            t0 = time.perf_counter()
            try:
                import torch
                # Ensure the src layout is importable even when `pip install -e .`
                # completed after this process started: sys.path is fixed at
                # startup, so a freshly written .pth file is not re-read here.
                src_dir = str(Path(__file__).parent / "src")
                if src_dir not in sys.path:
                    sys.path.insert(0, src_dir)
                from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # lazy import
                log.debug("importing ChatterboxMultilingualTTS took %.1fs", time.perf_counter() - t0)
                t1 = time.perf_counter()
                # Load in float16 on GPU for ~2x speedup (half VRAM, faster tensor cores)
                self.model = ChatterboxMultilingualTTS.from_pretrained(
                    device=device,
                    t3_model="v3",
                    torch_dtype=torch.float16 if device == "cuda" else None,
                )
                log.info("model loaded in %.1fs (device=%s)", time.perf_counter() - t1, device)
                self.root.after(0, self._on_model_loaded, device)
            except ImportError:
                log.exception("model load: chatterbox import failed")
                self.root.after(0, self._on_model_error, "chatterbox not installed")
            except Exception as e:
                log.exception("model load failed")
                self.root.after(0, self._on_model_error, str(e))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_model_loaded(self, device: str):
        self.is_loading = False
        self.model_device = device
        self._set_ui_state(ready=True, status_text=f"就绪（设备：{device}）")
        self._append_history("系统", f"模型已加载到 {device}。\n")

    def _on_model_error(self, error_msg: str):
        self.is_loading = False
        self._set_ui_state(ready=False, status_text="模型加载出错")
        self._append_history("系统", f"错误：{error_msg}")
        messagebox.showerror("模型错误", f"模型加载失败：\n{error_msg}")

    # ---- Toolbar Actions ----

    def _on_detect(self):
        """Detect Config button: show hardware report in history."""
        log.info("toolbar: Detect Config clicked")
        self._append_history("系统", "正在检测硬件...\n")
        t0 = time.perf_counter()
        info = detect_hardware()
        log.debug("hardware detection took %.2fs", time.perf_counter() - t0)
        report = format_detection_report(info)
        self._append_history("系统", report)

    def _on_auto_configure(self):
        """Auto Configure button: detect hardware, test mirrors, install CUDA torch."""
        log.info("toolbar: Auto Configure clicked")
        self._append_history("系统", "开始自动配置...\n")

        def _worker():
            # Step 1: Detect hardware
            log.debug("auto-config step 1/5: hardware detection")
            self.root.after(0, self._append_history, "系统", "步骤 1/5：正在检测硬件...")
            info = detect_hardware()
            cuda_driver = info.get("cuda_driver_ver", "N/A")
            if cuda_driver in ("N/A", "Unknown"):
                log.warning("auto-config: no GPU detected, aborting")
                self.root.after(0, self._append_history, "系统",
                               "未检测到 NVIDIA GPU，无法安装 CUDA 版 PyTorch。\n")
                self.root.after(0, messagebox.showinfo, "无 GPU", "您的系统没有 NVIDIA GPU。\n将使用 CPU 模式。")
                return

            torch_ver = get_required_torch_version()
            suffix = resolve_pytorch_cuda_suffix(cuda_driver, torch_ver)
            self._cuda_suffix = suffix
            log.info("auto-config: driver=%s torch=%s suffix=cu%s", cuda_driver, torch_ver, suffix)
            self.root.after(0, self._append_history, "系统",
                           f"  GPU：{info.get('gpu_name')}，驱动：{cuda_driver}\n"
                           f"  CUDA 后缀：cu{suffix}（torch {torch_ver}）\n")

            # Step 2: Test mirrors
            log.debug("auto-config step 2/5: mirror testing")
            self.root.after(0, self._append_history, "系统", "步骤 2/5：正在测试镜像速度...")
            mirror_logs = []

            def _log(msg):
                mirror_logs.append(msg)
                self.root.after(0, self._append_history, "系统", f"  {msg}")

            try:
                best_name, best_url, pt_url = find_best_mirrors(
                    suffix,
                    callback=_log
                )
                log.info("auto-config: best mirror=%s, pt_url=%s", best_name, pt_url)
            except Exception as e:
                best_name, best_url = "pypi.org", "https://pypi.org/simple/"
                log.warning("auto-config: mirror test failed — %s", e)

            self._best_mirror_url = best_url

            # Step 3: Generate install command
            log.debug("auto-config step 3/5: generating install command")
            self.root.after(0, self._append_history, "系统", "\n步骤 3/5：正在准备安装命令...")
            force = info["torch_installed"] and not info["torch_cuda_available"]
            cmd = get_install_command(
                python_exe=sys.executable,
                torch_version=torch_ver,
                cuda_suffix=suffix,
                pypi_mirror_url=best_url,
                force_reinstall=force,
            )
            log.info("auto-config: install cmd length=%d force=%s", len(cmd), force)
            self.root.after(0, self._append_history, "系统",
                           f"  镜像：{best_name}\n  命令：{cmd[:120]}...\n")

            # Step 4: Ask user and install
            self.root.after(0, self._prompt_install, cmd, force, best_name, cuda_driver)

        threading.Thread(target=_worker, daemon=True).start()

    def _prompt_install(self, cmd: str, force: bool, mirror: str, driver: str):
        """Show confirmation dialog, then start pip install if confirmed."""
        log.info("prompt_install: showing askyesno dialog (force=%s mirror=%s)", force, mirror)
        msg = (
            f"CUDA 驱动：{driver}\n"
            f"镜像：{mirror}\n"
            f"{'将用 CUDA 版替换 CPU 版 PyTorch。' if force else '将安装 CUDA 版 PyTorch。'}\n"
            f"之后将自动安装 chatterbox 依赖（pip install -e .[mic]）。\n\n"
            f"可能需要较长时间（约 2.5 GB 下载）。是否继续？"
        )
        ok = messagebox.askyesno("安装 CUDA 版 PyTorch？", msg)
        if not ok:
            log.info("prompt_install: user cancelled")
            self._append_history("系统", "用户取消了安装。\n")
            return

        log.info("prompt_install: user confirmed — starting pip install")
        self._append_history("系统", "正在运行：pip install ...\n")
        self._set_ui_state(loading=True)

        def _on_line(line):
            progress = parse_pip_progress(line)
            if progress:
                self.root.after(0, self.status_label.configure, {"text": progress})

        def _on_done(code, elapsed):
            self.root.after(0, self._on_configure_done, code, elapsed)

        run_pip_install(cmd, on_output=_on_line, on_complete=_on_done)

    def _on_configure_done(self, code: int, elapsed: float):
        """Called when the CUDA PyTorch install completes."""
        log.info("torch install done: exit_code=%d elapsed=%.1fs", code, elapsed)
        self._set_ui_state(ready=False, status_text="检查中...")
        if code == 0:
            self._append_history("系统", f"PyTorch 安装完成（{elapsed:.0f} 秒）。\n")
            self._install_chatterbox()
        else:
            log.error("torch install failed: exit_code=%d", code)
            self._append_history("系统", "PyTorch 安装失败。\n")
            self.status_label.configure(text="就绪")

    def _install_chatterbox(self):
        """Install the chatterbox package and its remaining dependencies."""
        log.info("chatterbox install: starting pip install -e .[mic]")
        self._append_history("系统", "步骤 5/5：正在安装 chatterbox 依赖...\n")
        self.status_label.configure(text="正在安装 chatterbox 依赖...")

        project_dir = Path(__file__).parent
        mirror = getattr(self, "_best_mirror_url", None)
        cuda_suffix = getattr(self, "_cuda_suffix", None)
        cmd = get_chatterbox_install_command(
            sys.executable, str(project_dir), mirror, cuda_suffix
        )
        log.info("chatterbox install: cmd length=%d", len(cmd))

        def _on_line(line):
            progress = parse_pip_progress(line)
            if progress:
                self.root.after(0, self.status_label.configure, {"text": progress})

        def _on_done(code, elapsed):
            self.root.after(0, self._on_chatterbox_done, code, elapsed)

        run_pip_install(cmd, on_output=_on_line, on_complete=_on_done)

    def _on_chatterbox_done(self, code: int, elapsed: float):
        """Called when the chatterbox install completes."""
        log.info("chatterbox install done: exit_code=%d elapsed=%.1fs", code, elapsed)
        if code == 0:
            self._append_history("系统", f"chatterbox 依赖安装完成（{elapsed:.0f} 秒）。\n")
            # Re-check CUDA in a fresh subprocess instead of reloading torch
            # in-process. Reloading an already-imported torch on Windows hits
            # WinError 127 because pip has replaced the loaded DLL on disk.
            threading.Thread(target=self._recheck_cuda_worker, daemon=True).start()
        else:
            log.error("chatterbox install failed: exit_code=%d", code)
            self._append_history("系统", "chatterbox 依赖安装失败，请手动运行：pip install -e .[mic]\n")
            self.status_label.configure(text="就绪")

    def _recheck_cuda_worker(self):
        """Detect CUDA availability in a subprocess after torch (re)install."""
        script = (
            "import torch;"
            "print('CUDA_OK' if torch.cuda.is_available() else 'CUDA_NO')"
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True, text=True, timeout=120,
            )
            output = f"{proc.stdout or ''}\n{proc.stderr or ''}"
            cuda_ok = proc.returncode == 0 and "CUDA_OK" in output
            log.info("re-check CUDA subprocess: returncode=%d cuda_ok=%s",
                     proc.returncode, cuda_ok)
        except Exception as e:
            log.warning("re-check torch via subprocess failed: %s", e)
            cuda_ok = False
        self.root.after(0, self._on_recheck_cuda_done, cuda_ok)

    def _on_recheck_cuda_done(self, cuda_ok: bool):
        if cuda_ok:
            log.info("CUDA now available after install — switching to GPU")
            self.current_device.set("cuda")
            self._append_history("系统", "CUDA 现在可用了！正在切换到 GPU。\n")
            self._load_model()
        else:
            log.warning("CUDA still unavailable after install")
            self._append_history("系统", "仍无 CUDA 可用，可能需要重启。\n")
            self.status_label.configure(text="就绪")

    def _on_device_switch(self, event):
        """Handle device dropdown selection."""
        new_device = self.current_device.get()
        log.info("toolbar: device switch requested → %s", new_device)

        # Determine the actual device the model is currently on
        current_actual = self.model_device or "cpu"

        # No change — model is already on the target device
        if new_device == current_actual and self.model is not None:
            log.debug("device switch: already on %s — no-op", current_actual)
            return

        # GPU requested but not available
        if new_device == "cuda":
            if not is_torch_cuda_available():
                log.warning("device switch: GPU requested but CUDA unavailable")
                messagebox.showinfo("GPU 不可用",
                                   "CUDA 不可用，请先运行「自动配置」。")
                self.current_device.set("cpu")
                return

        # Model loading in progress — block
        if self.is_loading:
            log.warning("device switch: blocked — model is loading")
            messagebox.showwarning("忙碌", "模型正在加载，请稍候。")
            self.current_device.set(current_actual)
            return

        # Ask for confirmation
        ok = messagebox.askyesno(
            "切换设备",
            f"切换到设备 {new_device}？\n\n"
            f"这将重新加载模型（CPU 约 2-5 分钟，GPU 约 1 分钟）。"
        )
        if not ok:
            log.info("device switch: user cancelled")
            self.current_device.set(current_actual)
            return

        # Reload model on new device
        log.info("device switch: confirmed — reloading model on %s", new_device)
        self.model = None
        self.model_device = None
        self._append_history("系统", f"正在切换到设备 {new_device}...\n")
        self._load_model()

    # ---- Mic Output (route TTS to virtual microphone) ----

    def _on_toggle_mic(self):
        """Toggle TTS audio routing to the virtual microphone."""
        if not self.output_to_mic.get():
            self._enable_mic_output()
        else:
            self._disable_mic_output()

    def _enable_mic_output(self):
        log.info("mic output: enabling")
        try:
            from audio_router import (  # lazy import
                AudioRouter,
                AudioRouterError,
                find_voicemeeter_exe,
                is_voicemeeter_running,
            )
            from mic_player import MicPlayer  # lazy import
        except ImportError as e:
            log.warning("mic output: missing dependencies — %s", e)
            self._append_history("系统", "麦克风输出不可用：缺少依赖（pycaw/voicemeeterlib/sounddevice）。\n")
            messagebox.showwarning("麦克风输出", "缺少依赖。请运行：pip install -e .[mic]")
            return

        missing = _missing_mic_dependencies()
        if missing:
            log.warning("mic output: missing optional dependencies — %s", ", ".join(missing))
            self._append_history("系统", "麦克风输出不可用：缺少依赖（" + ", ".join(missing) + "）。\n")
            messagebox.showwarning("麦克风输出", "缺少依赖。请运行：pip install -e .[mic]")
            return

        if self.mic_router is None:
            self.mic_router = AudioRouter(debug=True, on_debug=lambda m: log.debug("router: %s", m))
        if self.mic_player is None:
            self.mic_player = MicPlayer(debug=True, on_debug=lambda m: log.debug("player: %s", m))

        if not self.mic_router.connect(auto_start=True):
            exe = find_voicemeeter_exe()
            running = is_voicemeeter_running()
            if exe is None:
                msg = "未找到 VoiceMeeter，请先安装 VoiceMeeter。"
            elif not running:
                msg = "已安装 VoiceMeeter 但未运行（自动启动失败），请手动启动。"
            else:
                msg = "VoiceMeeter 正在运行但无法连接。"
            self._append_history("系统", msg + "\n")
            messagebox.showwarning("麦克风输出", msg)
            return

        if not self.mic_player.is_available:
            self._append_history("系统", "未找到 VoiceMeeter VAIO 输入设备。\n")
            self.mic_router.disconnect()
            messagebox.showerror("麦克风输出", "未找到 VoiceMeeter VAIO 输入设备。")
            return

        try:
            snap = self.mic_router.capture()
            self.mic_router.save_snapshot(snap)
            self.mic_router.enable_tts_to_mic()
        except AudioRouterError as e:
            self._append_history("系统", f"麦克风路由失败：{e}\n")
            self.mic_router.disconnect()
            messagebox.showerror("麦克风输出", str(e))
            return

        self.output_to_mic.set(True)
        self.btn_mic.configure(text="麦克风输出：开")
        self._append_history("系统", "麦克风输出已开启。请将 QQ 的麦克风设置为「VoiceMeeter Out B1」。\n")

    def _disable_mic_output(self):
        log.info("mic output: disabling")
        self.output_to_mic.set(False)
        self.btn_mic.configure(text="麦克风输出：关")
        if self.mic_player is not None:
            self.mic_player.stop()
        if self.mic_router is not None:
            snap = self.mic_router.load_snapshot()
            if snap is not None:
                self.mic_router.restore(snap)
            self.mic_router.clear_snapshot()
            self.mic_router.disconnect()
        self._append_history("系统", "麦克风输出已关闭。\n")

    def _on_close(self):
        """Restore audio routing (if enabled) before closing the window."""
        if self.output_to_mic.get():
            self._disable_mic_output()
        self.root.destroy()

    # ---- TTS Synthesis ----

    def _on_send(self):
        text = self.input_text.get("1.0", "end-1c").strip()
        if not text:
            return
        if self.is_synthesizing:
            log.warning("send blocked: already synthesizing")
            messagebox.showwarning("忙碌", "仍在处理上一个请求。")
            return
        if self.is_loading or self.model is None:
            log.warning("send blocked: model not ready (loading=%s, model=%s)",
                       self.is_loading, self.model is not None)
            messagebox.showwarning("忙碌", "模型仍在加载。")
            return

        cfg_weight = self.cfg_weight.get()
        output_to_mic = self.output_to_mic.get()
        keep_audio = self.keep_audio.get()
        log.info("send: text_len=%d cfg_weight=%.2f text=%.40s", len(text), cfg_weight, text)
        self._append_history("你", text)
        self.input_text.delete("1.0", tk.END)
        self.is_synthesizing = True
        self._set_ui_state(synthesizing=True, status_text=f"正在合成：{text[:30]}...")
        self._append_history("系统", "正在合成...")

        def _worker():
            t0 = time.perf_counter()
            try:
                import torchaudio as ta  # lazy import
                wav = self.model.generate(
                    text, language_id="zh", n_cfm_timesteps=2, cfg_weight=cfg_weight
                )
                gen_elapsed = time.perf_counter() - t0
                log.info("synthesis: generate took %.1fs, wav_len=%d samples", gen_elapsed, len(wav))
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:17]
                out_path = OUTPUT_DIR / f"tts_{timestamp}.wav"
                ta.save(str(out_path), wav, self.model.sr)
                log.info("synthesis: saved to %s (total %.1fs)", out_path.name, time.perf_counter() - t0)

                def _remove_temp():
                    if keep_audio:
                        return
                    try:
                        out_path.unlink(missing_ok=True)
                        log.info("temp audio removed: %s", out_path.name)
                    except OSError as e:
                        log.warning("failed to remove temp audio %s: %s", out_path.name, e)

                if output_to_mic and self.mic_player is not None:
                    try:
                        from mic_player import wav_to_samples  # lazy import
                        samples = wav_to_samples(wav)
                        # When not keeping the file, delete it once playback ends.
                        self.mic_player.play(samples, self.model.sr, on_finished=_remove_temp)
                        log.info("mic output: playing %d samples to virtual mic", len(samples))
                    except Exception as e:
                        log.warning("mic output failed: %s", e)
                        _remove_temp()
                else:
                    _remove_temp()

                self.root.after(0, self._on_synth_done, str(out_path), keep_audio)
            except Exception as e:
                log.exception("synthesis failed")
                self.root.after(0, self._on_synth_error, str(e))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_synth_done(self, path: str, keep_audio: bool):
        self.is_synthesizing = False
        self._set_ui_state(ready=True, status_text="就绪")
        if keep_audio:
            self._append_history("系统", f"已保存：{Path(path).name}")
        else:
            self._append_history("系统", "已合成（未保留文件）")
        self.input_text.focus_set()

    def _on_synth_error(self, error_msg: str):
        self.is_synthesizing = False
        self._set_ui_state(ready=True, status_text="合成过程中出错")
        self._append_history("系统", f"错误：{error_msg}")
        messagebox.showerror("合成错误", error_msg)

    # ---- Helpers ----

    def _append_history(self, speaker: str, message: str):
        self.history_text.configure(state=tk.NORMAL)
        self.history_text.insert(tk.END, f"[{speaker}] {message}\n")
        self.history_text.see(tk.END)
        self.history_text.configure(state=tk.DISABLED)

    def _set_ui_state(self, *, loading=False, ready=False, synthesizing=False, status_text=""):
        self.status_label.configure(text=status_text)
        if loading:
            self.progress.pack(after=self.status_label)
            self.progress.start(10)
            self.send_btn.configure(state=tk.DISABLED)
            self.input_text.configure(state=tk.DISABLED)
        elif synthesizing:
            self.progress.pack(after=self.status_label)
            self.progress.start(10)
            self.send_btn.configure(state=tk.DISABLED)
        elif ready:
            self.progress.stop()
            self.progress.pack_forget()
            self.send_btn.configure(state=tk.NORMAL)
            self.input_text.configure(state=tk.NORMAL)
        else:
            self.progress.stop()
            self.progress.pack_forget()
            self.send_btn.configure(state=tk.DISABLED)

    def _on_enter_key(self, event):
        """Trigger send on Enter (without Ctrl)."""
        if not (event.state & 0x4):  # Ctrl not pressed
            self._on_send()
            return "break"


if __name__ == "__main__":
    root = tk.Tk()
    app = TTSApp(root)
    root.mainloop()
