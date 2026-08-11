"""Simulate user switching the inference device (CPU ↔ GPU).

Usage:
    python simulate_device_switch.py
"""

import sys
import time
import tkinter as tk
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import gui_app


class C:
    G = "\033[92m"; R = "\033[91m"; Y = "\033[93m"; C = "\033[96m"
    B = "\033[1m"; Z = "\033[0m"


def log(tag: str, msg: str, ok: bool | None = None):
    if ok is True:
        m = f"{C.G}[OK]{C.Z}"
    elif ok is False:
        m = f"{C.R}[FAIL]{C.Z}"
    else:
        m = f"{C.C}[..]{C.Z}"
    print(f"  {m} {C.B}{tag}:{C.Z} {msg}", flush=True)


class DeviceSwitchSimulator:
    def __init__(self):
        self.app = None
        self.root = None
        self.errors = []
        self.warnings = []
        self.phase = 0
        self.deadline: float = 0

    def _history(self) -> str:
        try:
            self.app.history_text.configure(state=tk.NORMAL)
            s = self.app.history_text.get("1.0", "end-1c")
            self.app.history_text.configure(state=tk.DISABLED)
            return s
        except Exception:
            return ""

    # ── Phases ──

    def _start(self):
        print(f"\n{C.B}{C.C}{'=' * 60}{C.Z}")
        print(f"{C.B}{C.C}  Device Switch Simulation{C.Z}")
        print(f"{C.B}{C.C}{'=' * 60}{C.Z}")

        self.root = tk.Tk()
        self.root.title("Chatterbox TTS - Device Switch Test")
        self.root.after(100, self._phase_launch)
        self.root.mainloop()

        if self.errors:
            sys.exit(1)

    def _phase_launch(self):
        self.phase = 1
        print(f"\n{C.B}--- Phase 1: Launch & Check Initial Device ---{C.Z}")
        self.app = gui_app.TTSApp(self.root)

        device = self.app.current_device.get()
        log("Initial device", device)

        # Check CUDA availability
        cuda_ok = gui_app.is_torch_cuda_available()
        log("CUDA available", str(cuda_ok))

        if cuda_ok and device == "cuda":
            log("Auto-detection", "correctly selected GPU", ok=True)
        elif cuda_ok and device == "cpu":
            # This is a bug — CUDA is available but device is cpu
            log("Auto-detection", "BUG: CUDA available but device=cpu", ok=False)
            self.errors.append("Device auto-detection failed")
        elif not cuda_ok and device == "cpu":
            log("Auto-detection", "correctly selected CPU", ok=True)

        # Wait for model to load, then proceed
        log("Action", "waiting for model to load...")
        self.root.after(3000, self._poll_model_loaded, time.time() + 600)

    def _poll_model_loaded(self, deadline: float):
        """Wait for model to finish loading."""
        hist = self._history()
        if "[System] Model loaded" in hist:
            device = self.app.current_device.get()
            log("Model loaded", f"device={device}", ok=True)

            # Decide next action based on current device
            if device == "cpu" and gui_app.is_torch_cuda_available():
                self.root.after(500, self._phase_switch_to_gpu)
            elif device == "cuda":
                log("Status", "Already on GPU — testing switch to CPU then back")
                self.root.after(500, self._phase_switch_to_cpu)
            else:
                # CPU only, no GPU available
                log("Status", "CUDA not available — cannot test GPU switch")
                self.warnings.append("CUDA unavailable — GPU switch not tested")
                self._finish()
            return

        if time.time() > deadline:
            log("Model loaded", "timed out", ok=False)
            self.errors.append("Model load timed out")
            self._finish()
            return

        # Also check if "CUDA is now available" appeared (auto-config completed)
        if "CUDA is now available" in hist:
            device = self.app.current_device.get()
            log("Auto-config", "CUDA installed, device=" + device, ok=True)

        self.root.after(3000, self._poll_model_loaded, deadline)

    def _phase_switch_to_gpu(self):
        self.phase = 2
        print(f"\n{C.B}--- Phase 2: Switch CPU → GPU ---{C.Z}")

        # First, ensure the model is already loaded
        loaded = "[System] Model loaded" in self._history()
        if not loaded:
            log("Pre-check", "model not yet loaded — waiting")
            self.root.after(2000, self._phase_switch_to_gpu)
            return

        log("Action", "selecting 'cuda' in device dropdown")

        # Manually trigger the device switch
        self.app.current_device.set("cuda")
        self.app._on_device_switch(None)

        # Check result after switch attempt
        self.root.after(500, self._poll_switch_result, "cuda", time.time() + 600)

    def _phase_switch_to_cpu(self):
        self.phase = 2
        print(f"\n{C.B}--- Phase 2: Test GPU → CPU → GPU round-trip ---{C.Z}")

        loaded = "[System] Model loaded" in self._history()
        if not loaded:
            self.root.after(2000, self._phase_switch_to_cpu)
            return

        log("Action", "selecting 'cpu' in device dropdown")
        self.app.current_device.set("cpu")
        self.app._on_device_switch(None)

        self.root.after(500, self._poll_switch_result, "cpu", time.time() + 600)

    # This will be triggered by askyesno dialog
    def _poll_switch_result(self, target: str, deadline: float):
        """Poll for model reload after device switch."""
        hist = self._history()
        device_now = self.app.current_device.get()

        if self.app.is_loading:
            # Model is reloading — wait
            if "Switching device to" in hist and device_now == target:
                log("Switch", f"reloading model on {target}")
            if time.time() < deadline:
                self.root.after(3000, self._poll_switch_result, target, deadline)
            else:
                log("Switch reload", "timed out", ok=False)
                self.errors.append(f"Model reload on {target} timed out")
                self._finish()
            return

        if "[System] Model loaded" in hist:
            log("Switch", f"complete — model on {target}", ok=True)

            # If we just switched to CPU, now test switching back to GPU
            if target == "cpu" and gui_app.is_torch_cuda_available():
                print(f"\n{C.B}--- Phase 3: Switch CPU → GPU (round-trip) ---{C.Z}")
                self.root.after(500, self._phase_switch_to_gpu)
                return

            self._finish()
            return

        if time.time() < deadline:
            self.root.after(3000, self._poll_switch_result, target, deadline)
        else:
            log("Switch complete", "timed out", ok=False)
            self.errors.append(f"Device switch to {target} timed out")
            self._finish()

    def _finish(self):
        try:
            if self.root:
                self.root.destroy()
        except Exception:
            pass

        print(f"\n{C.B}{C.C}{'=' * 60}{C.Z}")
        if not self.errors and not self.warnings:
            print(f"{C.G}{C.B}  ALL CLEAN — Device switch works correctly{C.Z}")
        else:
            if self.errors:
                print(f"{C.R}{C.B}  ERRORS ({len(self.errors)}):{C.Z}")
                for e in self.errors:
                    print(f"    {C.R}x{C.Z} {e}")
            if self.warnings:
                print(f"{C.Y}{C.B}  WARNINGS ({len(self.warnings)}):{C.Z}")
                for w in self.warnings:
                    print(f"    {C.Y}⚠{C.Z} {w}")
        print(f"{C.B}{C.C}{'=' * 60}{C.Z}\n")


if __name__ == "__main__":
    DeviceSwitchSimulator()._start()
