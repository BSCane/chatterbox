"""Chatterbox Chinese TTS GUI application.

All ML dependencies (torch, chatterbox, torchaudio) are loaded lazily
so the GUI can start even when they are not installed. The user can then
use Detect Config / Auto Configure from the toolbar to set them up.
"""

import logging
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

# ---- Logger ----
# Writes to stderr so it never interferes with GUI stdout.
# Timestamp format: HH:MM:SS.mmm for concise readability.
_log = logging.getLogger("TTSApp")
_log.setLevel(logging.DEBUG)
_h = logging.StreamHandler(sys.stderr)
_h.setFormatter(logging.Formatter(
    "%(asctime)s.%(msecs)03d [GUI] %(levelname)-5s %(message)s",
    datefmt="%H:%M:%S"
))
_log.addHandler(_h)
_log.propagate = False  # don't bubble to root logger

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
        _log.info("TTSApp.__init__ start | python=%s", sys.version.split()[0])
        t0 = time.perf_counter()

        self.root = root
        self.root.title(WINDOW_TITLE)
        self.root.geometry(WINDOW_SIZE)
        self.root.resizable(True, True)

        self.model = None
        self.is_loading = False
        self.is_synthesizing = False
        self.current_device = tk.StringVar(value="cpu")

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        self._build_ui()
        _log.debug("UI built in %.2fs", time.perf_counter() - t0)
        self._check_deps_and_load()

        _log.info("TTSApp.__init__ done in %.2fs", time.perf_counter() - t0)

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

        # ── Send button ──
        btn_frame = ttk.Frame(self.root, padding=(10, 0, 10, 10))
        btn_frame.pack(fill=tk.X, side=tk.BOTTOM)
        self.send_btn = ttk.Button(
            btn_frame, text="Send", command=self._on_send, state=tk.DISABLED
        )
        self.send_btn.pack(side=tk.RIGHT, ipadx=20)

        self.input_text.focus_set()

    # ---- Dependency Check & Model Loading ----

    def _check_deps_and_load(self):
        deps = get_dependency_status()
        torch_ok = deps["torch_installed"]
        cb_ok = deps["chatterbox_installed"]
        cuda_ok = deps["torch_cuda_avail"]

        _log.info("deps check | torch=%s chatterbox=%s cuda=%s", torch_ok, cb_ok, cuda_ok)

        if torch_ok and cb_ok:
            self.dep_label.configure(text="Deps: OK", foreground="green")
            self._detect_and_decide_device()
            self._load_model()
        elif torch_ok:
            self.dep_label.configure(text="Deps: chatterbox missing", foreground="orange")
            _log.warning("chatterbox not installed — GUI will run in limited mode")
            self._append_history("System", "chatterbox not found. Please install: pip install -e .\n")
        else:
            self.dep_label.configure(text="Deps: torch missing", foreground="red")
            _log.warning("torch not installed — GUI will run in limited mode")
            self._append_history("System", "PyTorch not installed. Click 'Auto Configure' to set up.\n")

    def _detect_and_decide_device(self):
        """Detect GPU and set current_device."""
        try:
            import torch
            if torch.cuda.is_available():
                self.current_device.set("cuda")
                name = torch.cuda.get_device_name(0)
                mem = torch.cuda.get_device_properties(0).total_memory // (1024 ** 2)
                _log.info("device detected | gpu='%s' mem=%dMiB cuda=%s",
                          name, mem, torch.version.cuda)
                self._append_history("System", f"GPU detected: {name}\n")
            else:
                self.current_device.set("cpu")
                _log.info("device detected | no CUDA GPU → cpu")
                self._append_history("System", "No CUDA GPU found, using CPU.\n")
        except ImportError:
            self.current_device.set("cpu")
            _log.info("device detected | torch not installed → cpu")

    def _load_model(self, callback=None):
        """Start background model loading thread."""
        if self.is_loading:
            _log.debug("_load_model skipped — already loading")
            return
        self.is_loading = True
        self._set_ui_state(loading=True)

        device = self.current_device.get()
        _log.info("model loading started | device=%s", device)

        def _worker():
            t_start = time.perf_counter()
            try:
                os.environ["PKUSEG_HOME"] = str(Path(__file__).parent / ".pkuseg")
                from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # lazy import
                _log.debug("chatterbox imported in %.1fs", time.perf_counter() - t_start)
                self.model = ChatterboxMultilingualTTS.from_pretrained(
                    device=device, t3_model="v3"
                )
                elapsed = time.perf_counter() - t_start
                _log.info("model loaded | device=%s elapsed=%.1fs", device, elapsed)
                self.root.after(0, self._on_model_loaded, device)
            except ImportError:
                _log.error("model load failed | chatterbox not installed (ImportError)")
                self.root.after(0, self._on_model_error, "chatterbox not installed")
            except Exception as e:
                _log.error("model load failed | %s: %s", type(e).__name__, e)
                self.root.after(0, self._on_model_error, str(e))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_model_loaded(self, device: str):
        self.is_loading = False
        self._set_ui_state(ready=True, status_text=f"Ready (device: {device})")
        self._append_history("System", f"Model loaded on {device}.\n")
        _log.info("model ready | device=%s", device)

    def _on_model_error(self, error_msg: str):
        self.is_loading = False
        self._set_ui_state(ready=False, status_text="Error loading model")
        self._append_history("System", f"ERROR: {error_msg}")
        _log.error("model load callback error | %s", error_msg)
        messagebox.showerror("Model Error", f"Failed to load model:\n{error_msg}")

    # ---- Toolbar Actions ----

    def _on_detect(self):
        """Detect Config button: show hardware report in history."""
        _log.info("action=detect_config clicked")
        t0 = time.perf_counter()
        self._append_history("System", "Detecting hardware...\n")
        info = detect_hardware()
        report = format_detection_report(info)
        self._append_history("System", report)
        _log.info("action=detect_config done in %.2fs | gpu=%s cuda_driver=%s",
                  time.perf_counter() - t0,
                  info.get("gpu_name"), info.get("cuda_driver_ver"))

    def _on_auto_configure(self):
        """Auto Configure button: detect hardware, test mirrors, install CUDA torch."""
        _log.info("action=auto_configure clicked")
        t0 = time.perf_counter()
        self._append_history("System", "Starting auto-configuration...\n")

        def _worker():
            # Step 1: Detect hardware
            _log.debug("auto-configure step 1/4: hardware detection")
            self.root.after(0, self._append_history, "System", "Step 1/4: Detecting hardware...")
            info = detect_hardware()
            cuda_driver = info.get("cuda_driver_ver", "N/A")
            if cuda_driver in ("N/A", "Unknown"):
                _log.warning("auto-configure aborted | no NVIDIA GPU detected")
                self.root.after(0, self._append_history, "System",
                               "No NVIDIA GPU detected. Cannot install CUDA PyTorch.\n")
                self.root.after(0, messagebox.showinfo, "No GPU", "Your system does not have an NVIDIA GPU.\nCPU mode will be used.")
                return

            torch_ver = get_required_torch_version()
            suffix = resolve_pytorch_cuda_suffix(cuda_driver, torch_ver)
            _log.info("auto-configure hardware | gpu=%s driver=%s suffix=cu%s torch=%s",
                      info.get("gpu_name"), cuda_driver, suffix, torch_ver)
            self.root.after(0, self._append_history, "System",
                           f"  GPU: {info.get('gpu_name')}, Driver: {cuda_driver}\n"
                           f"  CUDA suffix: cu{suffix} (torch {torch_ver})\n")

            # Step 2: Test mirrors
            _log.debug("auto-configure step 2/4: mirror speed test")
            self.root.after(0, self._append_history, "System", "Step 2/4: Testing mirror speeds...")
            mirror_logs = []

            def _log_cb(msg):
                mirror_logs.append(msg)
                self.root.after(0, self._append_history, "System", f"  {msg}")

            try:
                best_name, best_url, pt_url = find_best_mirrors(
                    cuda_driver.split(".")[0] + "." + cuda_driver.split(".")[1],
                    callback=_log_cb
                )
                _log.info("auto-configure mirror selected | %s", best_name)
            except Exception as e:
                best_name, best_url = "pypi.org", "https://pypi.org/simple/"
                _log.error("auto-configure mirror test failed | %s", e)
                self.root.after(0, self._append_history, "System", f"  Mirror test failed: {e}")

            # Step 3: Generate install command
            _log.debug("auto-configure step 3/4: install command generation")
            self.root.after(0, self._append_history, "System", "\nStep 3/4: Preparing install command...")
            force = info["torch_installed"] and not info["torch_cuda_available"]
            cmd = get_install_command(
                python_exe=sys.executable,
                torch_version=torch_ver,
                cuda_suffix=suffix,
                pypi_mirror_url=best_url,
                force_reinstall=force,
            )
            _log.info("auto-configure install cmd | force=%s mirror=%s", force, best_name)
            self.root.after(0, self._append_history, "System",
                           f"  Mirror: {best_name}\n  Command: {cmd[:120]}...\n")

            # Step 4: Ask user and install
            _log.debug("auto-configure step 4/4: showing dialog")
            self.root.after(0, self._prompt_install, cmd, force, best_name, cuda_driver)

        threading.Thread(target=_worker, daemon=True).start()

    def _prompt_install(self, cmd: str, force: bool, mirror: str, driver: str):
        """Show confirmation dialog, then start pip install if confirmed."""
        msg = (
            f"CUDA Driver: {driver}\n"
            f"Mirror: {mirror}\n"
            f"{'Will replace CPU PyTorch with CUDA version.' if force else 'Will install CUDA PyTorch.'}\n\n"
            f"This may take a while (~2.5 GB download). Proceed?"
        )
        ok = messagebox.askyesno("Install CUDA PyTorch?", msg)
        if not ok:
            _log.info("action=install_prompt | user=CANCELLED")
            self._append_history("System", "Installation cancelled by user.\n")
            return

        _log.info("action=install_prompt | user=CONFIRMED mirror=%s force=%s", mirror, force)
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
        _log.info("action=install_done | exit_code=%d elapsed=%.1fs", code, elapsed)
        self._set_ui_state(ready=False, status_text="Checking...")
        if code == 0:
            self._append_history("System", f"Installation completed ({elapsed:.0f}s).\n")
            # Re-check CUDA
            try:
                import importlib
                import torch
                importlib.reload(torch)
                if torch.cuda.is_available():
                    self.current_device.set("cuda")
                    _log.info("action=install_done | CUDA now available → switching to GPU")
                    self._append_history("System", "CUDA is now available! Switching to GPU.\n")
                    self._load_model()
                else:
                    _log.warning("action=install_done | still no CUDA after install")
                    self._append_history("System", "Still no CUDA available. Restart may be needed.\n")
            except Exception as e:
                _log.error("action=install_done | re-check failed: %s", e)
                self._append_history("System", "Could not re-check torch. Restart recommended.\n")
        else:
            _log.error("action=install_done | pip install FAILED (exit_code=%d)", code)
            self._append_history("System", f"Installation failed (exit code: {code}).\n")
        self.status_label.configure(text="Ready")

    def _on_device_switch(self, event):
        """Handle device dropdown selection."""
        new_device = self.current_device.get()

        _log.info("action=device_switch | requested=%s", new_device)

        # Determine the actual current device
        try:
            import torch
            current_actual = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            current_actual = "cpu"

        # No change
        if new_device == current_actual and self.model is not None:
            _log.debug("action=device_switch | no-op (already on %s)", new_device)
            return

        # GPU requested but not available
        if new_device == "cuda":
            if not is_torch_cuda_available():
                _log.warning("action=device_switch | GPU unavailable, reset to cpu")
                messagebox.showinfo("GPU Unavailable",
                                   "CUDA is not available. Please run Auto Configure first.")
                self.current_device.set("cpu")
                return

        # Model loading in progress — block
        if self.is_loading:
            _log.debug("action=device_switch | blocked — model is loading")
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
            _log.info("action=device_switch | user cancelled")
            self.current_device.set(current_actual)
            return

        # Reload model on new device
        _log.info("action=device_switch | confirmed → reloading model on %s", new_device)
        self.model = None
        self._append_history("System", f"Switching device to {new_device}...\n")
        self._load_model()

    # ---- TTS Synthesis ----

    def _on_send(self):
        text = self.input_text.get("1.0", "end-1c").strip()
        if not text:
            _log.debug("action=send | empty text — skipped")
            return
        if self.is_synthesizing:
            _log.debug("action=send | blocked — already synthesizing")
            messagebox.showwarning("Busy", "Still processing previous request.")
            return
        if self.is_loading or self.model is None:
            _log.debug("action=send | blocked — model not ready (loading=%s model=%s)",
                       self.is_loading, self.model is not None)
            messagebox.showwarning("Busy", "Model is still loading.")
            return

        device = self.current_device.get()
        _log.info("action=send | text_len=%d device=%s text='%s'", len(text), device, text[:60])

        self._append_history("You", text)
        self.input_text.delete("1.0", tk.END)
        self.is_synthesizing = True
        self._set_ui_state(synthesizing=True, status_text=f"Synthesizing: {text[:30]}...")
        self._append_history("System", "Synthesizing...")

        def _worker():
            t_start = time.perf_counter()
            try:
                import torchaudio as ta  # lazy import
                wav = self.model.generate(text, language_id="zh")
                gen_time = time.perf_counter() - t_start
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:17]
                out_path = OUTPUT_DIR / f"tts_{timestamp}.wav"
                ta.save(str(out_path), wav, self.model.sr)
                total_time = time.perf_counter() - t_start
                _log.info("synth done | gen=%.1fs save=%.1fs total=%.1fs path=%s",
                          gen_time, total_time - gen_time, total_time, out_path.name)
                self.root.after(0, self._on_synth_done, str(out_path))
            except Exception as e:
                _log.error("synth failed | %s: %s after %.1fs",
                           type(e).__name__, e, time.perf_counter() - t_start)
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
            _log.debug("action=send | triggered by Enter key")
            self._on_send()
            return "break"


if __name__ == "__main__":
    root = tk.Tk()
    app = TTSApp(root)
    root.mainloop()
