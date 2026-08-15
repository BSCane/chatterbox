"""Chatterbox Chinese TTS GUI application.

All ML dependencies (torch, chatterbox, torchaudio) are loaded lazily so the
GUI can start even when they are not installed. setup.bat performs the full
device-optimized install; this GUI is a pure runtime client (detect hardware,
synthesize speech, route audio to the microphone).
"""

import importlib
import re
import sys
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk

# Local modules (pure Python, no ML deps)
from app_utils import (
    get_dependency_status,
    is_torch_cuda_available,
)
from hw_detect import (
    detect_hardware,
    format_detection_report,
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
WINDOW_SIZE = "960x560"
FONT_FAMILY = "Microsoft YaHei"

BTN_BG_NORMAL = "#2563EB"
BTN_BG_HOVER = "#1D4ED8"
BTN_BG_DISABLED = "#A0AEC0"
BTN_FG = "#FFFFFF"


def sanitize_audio_prefix(text: str, max_len: int = 20) -> str:
    """Return a filesystem-safe filename prefix derived from the input text."""
    cleaned = re.sub(r'[\\/:*?"<>|\r\n\t]', "", text).strip()
    return (cleaned[:max_len] or "语音").strip()


def _build_output_path(text: str, now: datetime | None = None) -> Path:
    """Build the saved-WAV path as "<text>_<MMDD_HHMMSS>.wav" (no year).

    The timestamp keeps only month/day + hour/minute/second so the name reads
    as the user input followed by the time, without the year. A numeric suffix
    is appended when a file with the same name already exists.
    """
    now = now or datetime.now()
    prefix = sanitize_audio_prefix(text)
    timestamp = now.strftime("%m%d_%H%M%S")
    path = OUTPUT_DIR / f"{prefix}_{timestamp}.wav"
    i = 1
    while path.exists():
        path = OUTPUT_DIR / f"{prefix}_{timestamp}_{i}.wav"
        i += 1
    return path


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
        self.cfg_weight = tk.DoubleVar(value=0.0)
        self.keep_audio = tk.BooleanVar(value=True)
        self.output_to_mic = tk.BooleanVar(value=False)
        self.mic_router = None
        self.mic_player = None
        self._audio_files: list[Path] = []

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
        self.btn_detect.pack(side=tk.LEFT, padx=(0, 16))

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

        # ── Main area (chat history + saved-audio history) ──
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(5, 0))

        history_frame = ttk.LabelFrame(main_frame, text="历史记录", padding=(10, 5))
        history_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.history_text = tk.Text(
            history_frame, height=12, wrap=tk.WORD, state=tk.DISABLED,
            font=(FONT_FAMILY, 10)
        )
        history_scroll = ttk.Scrollbar(history_frame, command=self.history_text.yview)
        self.history_text.configure(yscrollcommand=history_scroll.set)
        self.history_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        history_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        # Right-hand pane: saved audio files, oldest first, playable to the mic.
        audio_frame = ttk.LabelFrame(main_frame, text="历史语音", padding=(10, 5))
        audio_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))
        list_container = ttk.Frame(audio_frame)
        list_container.pack(fill=tk.BOTH, expand=True)
        self.audio_list = tk.Listbox(
            list_container, width=30, height=12, font=(FONT_FAMILY, 10)
        )
        audio_scroll = ttk.Scrollbar(list_container, command=self.audio_list.yview)
        self.audio_list.configure(yscrollcommand=audio_scroll.set)
        self.audio_list.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        audio_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.audio_list.bind("<Double-Button-1>", self._on_audio_select)
        btn_row = ttk.Frame(audio_frame)
        btn_row.pack(fill=tk.X, pady=(6, 0))
        self.play_audio_btn = ttk.Button(
            btn_row, text="播放选中", command=self._play_selected_audio
        )
        self.play_audio_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3))
        self.delete_audio_btn = ttk.Button(
            btn_row, text="删除选中", command=self._delete_selected_audio
        )
        self.delete_audio_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(3, 0))
        self._refresh_audio_history()

        # ── Bottom controls, stacked bottom-up so the send button sits
        # directly under the input box where users expect it ──
        # 1) Send + keep-audio row (very bottom, immediately below the input).
        action_row = ttk.Frame(self.root, padding=(10, 0, 10, 10))
        action_row.pack(fill=tk.X, side=tk.BOTTOM)
        self.keep_audio_check = ttk.Checkbutton(
            action_row, text="保留音频文件", variable=self.keep_audio
        )
        self.keep_audio_check.pack(side=tk.LEFT)
        self.send_btn = ttk.Button(
            action_row, text="发送", command=self._on_send, state=tk.DISABLED
        )
        self.send_btn.pack(side=tk.RIGHT, ipadx=20)

        # 2) Input area, directly above the send row.
        input_frame = ttk.LabelFrame(self.root, text="输入文本", padding=(10, 5))
        input_frame.pack(fill=tk.X, padx=10, pady=5, side=tk.BOTTOM)
        self.input_text = tk.Text(
            input_frame, height=2, wrap=tk.WORD,
            font=(FONT_FAMILY, 11)
        )
        self.input_text.pack(fill=tk.BOTH, expand=True)
        self.input_text.bind("<Return>", self._on_enter_key)
        self.input_text.bind("<Control-Return>", self._on_enter_key)

        # 3) CFG weight controls above the input box; the hint sits on its own
        # line so the controls never crowd anything.
        cfg_frame = ttk.Frame(self.root, padding=(10, 0))
        cfg_frame.pack(fill=tk.X, side=tk.BOTTOM)
        cfg_row = ttk.Frame(cfg_frame)
        cfg_row.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(cfg_row, text="CFG 权重：").pack(side=tk.LEFT)
        self.cfg_weight_scale = ttk.Scale(
            cfg_row, from_=0.0, to=1.0, variable=self.cfg_weight,
            orient=tk.HORIZONTAL, length=160,
            command=self._on_cfg_weight_change,
        )
        self.cfg_weight_scale.pack(side=tk.LEFT, padx=(6, 4))
        # Direct numeric entry, kept in sync with the slider in both directions.
        self.cfg_weight_entry_var = tk.StringVar(value="0.00")
        self.cfg_weight_entry = ttk.Spinbox(
            cfg_row, from_=0.0, to=1.0, increment=0.05, width=6,
            textvariable=self.cfg_weight_entry_var,
            command=self._on_cfg_weight_entry,
        )
        self.cfg_weight_entry.pack(side=tk.LEFT, padx=(0, 4))
        self.cfg_weight_entry.bind("<Return>", self._on_cfg_weight_entry)
        self.cfg_weight_entry.bind("<FocusOut>", self._on_cfg_weight_entry)
        self.cfg_weight_label = ttk.Label(cfg_row, text="0.00", width=5, anchor=tk.W)
        self.cfg_weight_label.pack(side=tk.LEFT)
        # In-GUI hint: higher CFG slows down generation.
        self.cfg_weight_hint = ttk.Label(
            cfg_frame, text="CFG越高，语音合成速度越慢",
            foreground="gray", font=(FONT_FAMILY, 9),
        )
        self.cfg_weight_hint.pack(side=tk.TOP, anchor=tk.W, pady=(2, 0))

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
            self._append_history("系统", "未找到 chatterbox。请运行 setup.bat 完成安装。\n")
        else:
            self.dep_label.configure(text="依赖：缺少 torch", foreground="red")
            self._append_history("系统", "未安装 PyTorch。请运行 setup.bat 完成安装。\n")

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
                                   "CUDA 不可用，请先运行 setup.bat 完成安装。")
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

    # ---- Saved Audio History ----

    def _refresh_audio_history(self):
        """Reload the right-hand audio list, oldest files first."""
        try:
            files = sorted(
                (p for p in OUTPUT_DIR.glob("*.wav") if p.is_file()),
                key=lambda p: p.stat().st_mtime,
            )
        except OSError:
            files = []
        self._audio_files = list(files)
        self.audio_list.delete(0, tk.END)
        for p in self._audio_files:
            self.audio_list.insert(tk.END, p.stem)

    def _on_audio_select(self, event):
        """Double-click on a saved audio entry plays it to the microphone."""
        self._play_selected_audio()

    def _play_selected_audio(self):
        selection = self.audio_list.curselection()
        if not selection:
            return
        idx = selection[0]
        if 0 <= idx < len(self._audio_files):
            self._play_audio_file(self._audio_files[idx])

    def _play_audio_file(self, path: Path):
        """Play a saved WAV file to the virtual microphone."""
        if not path.exists():
            self._append_history("系统", f"音频文件不存在：{path.name}\n")
            self._refresh_audio_history()
            return

        # Ensure mic output is enabled and connected before playback.
        if (not self.output_to_mic.get() or self.mic_player is None
                or self.mic_router is None or not self.mic_router.is_connected()):
            self._enable_mic_output()
            if not self.output_to_mic.get():
                return

        try:
            from mic_player import load_wav_file  # lazy import
            samples, sr = load_wav_file(path)
            self.mic_player.play(samples, sr)
            self._append_history("系统", f"正在播放：{path.name}\n")
        except Exception as e:
            log.exception("audio history playback failed")
            messagebox.showerror("播放", f"播放失败：{e}")

    def _delete_selected_audio(self):
        """Delete the selected saved audio file after confirmation."""
        selection = self.audio_list.curselection()
        if not selection:
            return
        idx = selection[0]
        if not (0 <= idx < len(self._audio_files)):
            return

        path = self._audio_files[idx]
        log.debug("audio history: delete requested for %s", path.name)
        if not messagebox.askyesno("删除音频", f"确定要删除「{path.stem}」吗？"):
            return

        try:
            path.unlink(missing_ok=True)
            log.info("audio history: deleted %s", path.name)
        except OSError as e:
            log.exception("audio history delete failed")
            messagebox.showerror("删除", f"删除失败：{e}")
            return

        self._append_history("系统", f"已删除：{path.name}\n")
        self._refresh_audio_history()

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
                out_path = _build_output_path(text)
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
            self._refresh_audio_history()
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
