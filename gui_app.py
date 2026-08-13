"""Chatterbox Chinese TTS GUI application.

All ML dependencies (torch, chatterbox, torchaudio) are loaded lazily
so the GUI can start even when they are not installed. The user can then
use Detect Config / Auto Configure from the toolbar to set them up.
"""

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

log = get_logger("gui")

# ---- Constants ----
OUTPUT_DIR = Path(__file__).parent / "temp_audio"
WINDOW_TITLE = "Chatterbox TTS - Chinese"
WINDOW_SIZE = "780x560"
FONT_FAMILY = "Microsoft YaHei"

BTN_BG_NORMAL = "#2563EB"
BTN_BG_HOVER = "#1D4ED8"
BTN_BG_DISABLED = "#A0AEC0"
BTN_FG = "#FFFFFF"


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

        self.btn_detect = ttk.Button(toolbar, text="Detect Config", command=self._on_detect)
        self.btn_detect.pack(side=tk.LEFT, padx=(0, 8))

        self.btn_configure = ttk.Button(toolbar, text="Auto Configure", command=self._on_auto_configure)
        self.btn_configure.pack(side=tk.LEFT, padx=(0, 16))

        ttk.Label(toolbar, text="Device:").pack(side=tk.LEFT, padx=(0, 4))
        self.device_combo = ttk.Combobox(
            toolbar, textvariable=self.current_device,
            values=["cpu", "cuda"], state="readonly", width=8
        )
        self.device_combo.pack(side=tk.LEFT)
        self.device_combo.bind("<<ComboboxSelected>>", self._on_device_switch)

        self.btn_mic = ttk.Button(
            toolbar, text="Mic Output: OFF", command=self._on_toggle_mic
        )
        self.btn_mic.pack(side=tk.LEFT, padx=(16, 0))

        # Dependency status label
        self.dep_label = ttk.Label(toolbar, text="Deps: checking...", foreground="gray")
        self.dep_label.pack(side=tk.RIGHT)

        # ── Status bar ──
        status_frame = ttk.Frame(self.root, padding=(10, 4))
        status_frame.pack(fill=tk.X)
        self.status_label = ttk.Label(status_frame, text="Initializing...", foreground="gray")
        self.status_label.pack(anchor=tk.W)
        self.progress = ttk.Progressbar(status_frame, mode="indeterminate")

        # ── History area ──
        history_frame = ttk.LabelFrame(self.root, text="History", padding=(10, 5))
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
        input_frame = ttk.LabelFrame(self.root, text="Input Text", padding=(10, 5))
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
        ttk.Label(cfg_frame, text="CFG weight:").pack(side=tk.LEFT)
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

        self.send_btn = ttk.Button(
            btn_frame, text="Send", command=self._on_send, state=tk.DISABLED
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
            self.dep_label.configure(text="Deps: OK", foreground="green")
            self._detect_and_decide_device()
            self._load_model()
        elif torch_ok:
            self.dep_label.configure(text="Deps: chatterbox missing", foreground="orange")
            self._append_history("System", "chatterbox not found. Please install: pip install -e .\n")
        else:
            self.dep_label.configure(text="Deps: torch missing", foreground="red")
            self._append_history("System", "PyTorch not installed. Click 'Auto Configure' to set up.\n")

    def _detect_and_decide_device(self):
        """Detect GPU and set current_device."""
        try:
            import torch
            if torch.cuda.is_available():
                self.current_device.set("cuda")
                name = torch.cuda.get_device_name(0)
                log.info("device detected: cuda (%s)", name)
                self._append_history("System", f"GPU detected: {name}\n")
            else:
                self.current_device.set("cpu")
                log.info("device detected: cpu (cuda not available)")
                self._append_history("System", "No CUDA GPU found, using CPU.\n")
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
                os.environ["PKUSEG_HOME"] = str(Path(__file__).parent / ".pkuseg")
                import torch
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
        self._set_ui_state(ready=True, status_text=f"Ready (device: {device})")
        self._append_history("System", f"Model loaded on {device}.\n")

    def _on_model_error(self, error_msg: str):
        self.is_loading = False
        self._set_ui_state(ready=False, status_text="Error loading model")
        self._append_history("System", f"ERROR: {error_msg}")
        messagebox.showerror("Model Error", f"Failed to load model:\n{error_msg}")

    # ---- Toolbar Actions ----

    def _on_detect(self):
        """Detect Config button: show hardware report in history."""
        log.info("toolbar: Detect Config clicked")
        self._append_history("System", "Detecting hardware...\n")
        t0 = time.perf_counter()
        info = detect_hardware()
        log.debug("hardware detection took %.2fs", time.perf_counter() - t0)
        report = format_detection_report(info)
        self._append_history("System", report)

    def _on_auto_configure(self):
        """Auto Configure button: detect hardware, test mirrors, install CUDA torch."""
        log.info("toolbar: Auto Configure clicked")
        self._append_history("System", "Starting auto-configuration...\n")

        def _worker():
            # Step 1: Detect hardware
            log.debug("auto-config step 1/4: hardware detection")
            self.root.after(0, self._append_history, "System", "Step 1/4: Detecting hardware...")
            info = detect_hardware()
            cuda_driver = info.get("cuda_driver_ver", "N/A")
            if cuda_driver in ("N/A", "Unknown"):
                log.warning("auto-config: no GPU detected, aborting")
                self.root.after(0, self._append_history, "System",
                               "No NVIDIA GPU detected. Cannot install CUDA PyTorch.\n")
                self.root.after(0, messagebox.showinfo, "No GPU", "Your system does not have an NVIDIA GPU.\nCPU mode will be used.")
                return

            torch_ver = get_required_torch_version()
            suffix = resolve_pytorch_cuda_suffix(cuda_driver, torch_ver)
            log.info("auto-config: driver=%s torch=%s suffix=cu%s", cuda_driver, torch_ver, suffix)
            self.root.after(0, self._append_history, "System",
                           f"  GPU: {info.get('gpu_name')}, Driver: {cuda_driver}\n"
                           f"  CUDA suffix: cu{suffix} (torch {torch_ver})\n")

            # Step 2: Test mirrors
            log.debug("auto-config step 2/4: mirror testing")
            self.root.after(0, self._append_history, "System", "Step 2/4: Testing mirror speeds...")
            mirror_logs = []

            def _log(msg):
                mirror_logs.append(msg)
                self.root.after(0, self._append_history, "System", f"  {msg}")

            try:
                best_name, best_url, pt_url = find_best_mirrors(
                    cuda_driver.split(".")[0] + "." + cuda_driver.split(".")[1],
                    callback=_log
                )
                log.info("auto-config: best mirror=%s, pt_url=%s", best_name, pt_url)
            except Exception as e:
                best_name, best_url = "pypi.org", "https://pypi.org/simple/"
                log.warning("auto-config: mirror test failed — %s", e)

            # Step 3: Generate install command
            log.debug("auto-config step 3/4: generating install command")
            self.root.after(0, self._append_history, "System", "\nStep 3/4: Preparing install command...")
            force = info["torch_installed"] and not info["torch_cuda_available"]
            cmd = get_install_command(
                python_exe=sys.executable,
                torch_version=torch_ver,
                cuda_suffix=suffix,
                pypi_mirror_url=best_url,
                force_reinstall=force,
            )
            log.info("auto-config: install cmd length=%d force=%s", len(cmd), force)
            self.root.after(0, self._append_history, "System",
                           f"  Mirror: {best_name}\n  Command: {cmd[:120]}...\n")

            # Step 4: Ask user and install
            self.root.after(0, self._prompt_install, cmd, force, best_name, cuda_driver)

        threading.Thread(target=_worker, daemon=True).start()

    def _prompt_install(self, cmd: str, force: bool, mirror: str, driver: str):
        """Show confirmation dialog, then start pip install if confirmed."""
        log.info("prompt_install: showing askyesno dialog (force=%s mirror=%s)", force, mirror)
        msg = (
            f"CUDA Driver: {driver}\n"
            f"Mirror: {mirror}\n"
            f"{'Will replace CPU PyTorch with CUDA version.' if force else 'Will install CUDA PyTorch.'}\n\n"
            f"This may take a while (~2.5 GB download). Proceed?"
        )
        ok = messagebox.askyesno("Install CUDA PyTorch?", msg)
        if not ok:
            log.info("prompt_install: user cancelled")
            self._append_history("System", "Installation cancelled by user.\n")
            return

        log.info("prompt_install: user confirmed — starting pip install")
        self._append_history("System", f"Running: pip install ...\n")
        self._set_ui_state(loading=True)

        def _on_line(line):
            progress = parse_pip_progress(line)
            if progress:
                self.root.after(0, self.status_label.configure, {"text": progress})

        def _on_done(code, elapsed):
            self.root.after(0, self._on_configure_done, code, elapsed)

        run_pip_install(cmd, on_output=_on_line, on_complete=_on_done)

    def _on_configure_done(self, code: int, elapsed: float):
        """Called when pip install completes."""
        log.info("pip install done: exit_code=%d elapsed=%.1fs", code, elapsed)
        self._set_ui_state(ready=False, status_text="Checking...")
        if code == 0:
            self._append_history("System", f"Installation completed ({elapsed:.0f}s).\n")
            # Re-check CUDA
            try:
                import importlib
                import torch
                importlib.reload(torch)
                if torch.cuda.is_available():
                    log.info("CUDA now available after install — switching to GPU")
                    self.current_device.set("cuda")
                    self._append_history("System", "CUDA is now available! Switching to GPU.\n")
                    self._load_model()
                else:
                    log.warning("CUDA still unavailable after install")
                    self._append_history("System", "Still no CUDA available. Restart may be needed.\n")
            except Exception as e:
                log.warning("re-check torch after install failed: %s", e)
                self._append_history("System", "Could not re-check torch. Restart recommended.\n")
        else:
            log.error("pip install failed: exit_code=%d", code)
        self.status_label.configure(text="Ready")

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
                messagebox.showinfo("GPU Unavailable",
                                   "CUDA is not available. Please run Auto Configure first.")
                self.current_device.set("cpu")
                return

        # Model loading in progress — block
        if self.is_loading:
            log.warning("device switch: blocked — model is loading")
            messagebox.showwarning("Busy", "Model is currently loading. Please wait.")
            self.current_device.set(current_actual)
            return

        # Ask for confirmation
        ok = messagebox.askyesno(
            "Switch Device",
            f"Switch device to {new_device}?\n\n"
            f"This will reload the model (~2-5 min on CPU, ~1 min on GPU)."
        )
        if not ok:
            log.info("device switch: user cancelled")
            self.current_device.set(current_actual)
            return

        # Reload model on new device
        log.info("device switch: confirmed — reloading model on %s", new_device)
        self.model = None
        self.model_device = None
        self._append_history("System", f"Switching device to {new_device}...\n")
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
            self._append_history("System", "Mic output unavailable: missing deps (pycaw/voicemeeterlib/sounddevice).\n")
            messagebox.showwarning("Mic Output", "Missing dependencies. Run: pip install -e .[mic]")
            return

        if self.mic_router is None:
            self.mic_router = AudioRouter(debug=True, on_debug=lambda m: log.debug("router: %s", m))
        if self.mic_player is None:
            self.mic_player = MicPlayer(debug=True, on_debug=lambda m: log.debug("player: %s", m))

        if not self.mic_router.connect(auto_start=True):
            exe = find_voicemeeter_exe()
            running = is_voicemeeter_running()
            if exe is None:
                msg = "VoiceMeeter was not found. Please install VoiceMeeter first."
            elif not running:
                msg = "VoiceMeeter is installed but not running (auto-start failed). Please start it manually."
            else:
                msg = "VoiceMeeter is running but could not be connected."
            self._append_history("System", msg + "\n")
            messagebox.showwarning("Mic Output", msg)
            return

        if not self.mic_player.is_available:
            self._append_history("System", "VoiceMeeter VAIO input device not found.\n")
            self.mic_router.disconnect()
            messagebox.showerror("Mic Output", "VoiceMeeter VAIO input device not found.")
            return

        try:
            snap = self.mic_router.capture()
            self.mic_router.save_snapshot(snap)
            self.mic_router.enable_tts_to_mic()
        except AudioRouterError as e:
            self._append_history("System", f"Mic routing failed: {e}\n")
            self.mic_router.disconnect()
            messagebox.showerror("Mic Output", str(e))
            return

        self.output_to_mic.set(True)
        self.btn_mic.configure(text="Mic Output: ON")
        self._append_history("System", "Mic output enabled. Set QQ microphone to 'VoiceMeeter Out B1'.\n")

    def _disable_mic_output(self):
        log.info("mic output: disabling")
        self.output_to_mic.set(False)
        self.btn_mic.configure(text="Mic Output: OFF")
        if self.mic_player is not None:
            self.mic_player.stop()
        if self.mic_router is not None:
            snap = self.mic_router.load_snapshot()
            if snap is not None:
                self.mic_router.restore(snap)
            self.mic_router.clear_snapshot()
            self.mic_router.disconnect()
        self._append_history("System", "Mic output disabled.\n")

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
            messagebox.showwarning("Busy", "Still processing previous request.")
            return
        if self.is_loading or self.model is None:
            log.warning("send blocked: model not ready (loading=%s, model=%s)",
                       self.is_loading, self.model is not None)
            messagebox.showwarning("Busy", "Model is still loading.")
            return

        cfg_weight = self.cfg_weight.get()
        output_to_mic = self.output_to_mic.get()
        log.info("send: text_len=%d cfg_weight=%.2f text=%.40s", len(text), cfg_weight, text)
        self._append_history("You", text)
        self.input_text.delete("1.0", tk.END)
        self.is_synthesizing = True
        self._set_ui_state(synthesizing=True, status_text=f"Synthesizing: {text[:30]}...")
        self._append_history("System", "Synthesizing...")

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

                if output_to_mic and self.mic_player is not None:
                    try:
                        from mic_player import wav_to_samples  # lazy import
                        samples = wav_to_samples(wav)
                        self.mic_player.play(samples, self.model.sr)
                        log.info("mic output: playing %d samples to virtual mic", len(samples))
                    except Exception as e:
                        log.warning("mic output failed: %s", e)

                self.root.after(0, self._on_synth_done, str(out_path))
            except Exception as e:
                log.exception("synthesis failed")
                self.root.after(0, self._on_synth_error, str(e))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_synth_done(self, path: str):
        self.is_synthesizing = False
        self._set_ui_state(ready=True, status_text="Ready")
        self._append_history("System", f"Saved: {Path(path).name}")
        self.input_text.focus_set()

    def _on_synth_error(self, error_msg: str):
        self.is_synthesizing = False
        self._set_ui_state(ready=True, status_text="Error during synthesis")
        self._append_history("System", f"Error: {error_msg}")
        messagebox.showerror("Synthesis Error", error_msg)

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
