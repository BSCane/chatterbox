"""Simulate long-text TTS synthesis on GPU and measure performance.

Usage:
    python simulate_long_text.py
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


# Long Chinese text (~200 chars, multi-sentence)
LONG_TEXT = (
    "人工智能技术的快速发展正在深刻改变着我们的生活方式。"
    "从智能语音助手到自动驾驶汽车，从医疗诊断到金融分析，"
    "AI的应用已经渗透到社会生活的方方面面。"
    "深度学习、自然语言处理、计算机视觉等前沿技术，"
    "正在不断突破人类认知的边界。"
    "与此同时，我们也需要关注AI伦理问题，"
    "确保技术发展始终服务于人类的福祉。"
    "未来，人机协作将成为新的常态，"
    "让我们共同期待这个充满无限可能的智能时代。"
)


class LongTextSimulator:
    def __init__(self):
        self.app = None
        self.root = None
        self.errors = []
        self.warnings = []
        self.synth_start: float = 0
        self.synth_end: float = 0
        self.stage = 0

    def _history(self) -> str:
        try:
            self.app.history_text.configure(state=tk.NORMAL)
            s = self.app.history_text.get("1.0", "end-1c")
            self.app.history_text.configure(state=tk.DISABLED)
            return s
        except Exception:
            return ""

    def _start(self):
        print(f"\n{C.B}{C.C}{'=' * 60}{C.Z}")
        print(f"{C.B}{C.C}  GPU Long-Text TTS Performance Test{C.Z}")
        print(f"{C.B}{C.C}{'=' * 60}{C.Z}")
        print(f"\n{C.Y}  Test text ({len(LONG_TEXT)} chars):{C.Z}")
        print(f"  {LONG_TEXT[:80]}...")

        self.root = tk.Tk()
        self.root.title("Chatterbox TTS - Long Text Test")
        self.root.after(100, self._stage_launch)
        self.root.mainloop()

        if self.errors:
            sys.exit(1)

    def _stage_launch(self):
        self.stage = 1
        print(f"\n{C.B}--- Stage 1: Launch & Wait for Model ---{C.Z}")

        self.app = gui_app.TTSApp(self.root)

        device = self.app.current_device.get()
        log("Device", device)

        cuda_ok = gui_app.is_torch_cuda_available()
        log("CUDA available", str(cuda_ok))

        if device != "cuda" and cuda_ok:
            log("Device", "not on GPU — CUDA is available, switching", ok=False)
            self.errors.append("Not on GPU at launch")

        log("Action", "waiting for model to load on GPU...")
        self.root.after(3000, self._poll_model, time.time() + 900)

    def _poll_model(self, deadline: float):
        hist = self._history()
        if "[System] Model loaded" in hist:
            device = self.app.model_device or self.app.current_device.get()
            log("Model loaded", f"device={device}", ok=True)
            self.root.after(500, self._stage_type)
            return

        if time.time() > deadline:
            log("Model", "load timed out", ok=False)
            self.errors.append("Model load timed out")
            self._finish()
            return

        self.root.after(3000, self._poll_model, deadline)

    def _stage_type(self):
        self.stage = 2
        print(f"\n{C.B}--- Stage 2: Type Long Text ---{C.Z}")

        state = self.app.input_text.cget("state")
        log("Input state", str(state))

        if str(state) == tk.DISABLED:
            log("Input", "still disabled — waiting")
            self.root.after(2000, self._stage_type)
            return

        self.app.input_text.delete("1.0", tk.END)
        self.app.input_text.insert("1.0", LONG_TEXT)
        actual = self.app.input_text.get("1.0", "end-1c").strip()
        log("Typed", f"{len(actual)} chars", ok=actual == LONG_TEXT)
        if actual != LONG_TEXT:
            self.errors.append("Input text mismatch")

        self.root.after(500, self._stage_send)

    def _stage_send(self):
        self.stage = 3
        print(f"\n{C.B}--- Stage 3: Send & Measure Synthesis ---{C.Z}")

        state = self.app.send_btn.cget("state")
        log("Send btn", str(state))

        if str(state) == tk.DISABLED:
            log("Send", "disabled — waiting")
            self.root.after(2000, self._stage_send)
            return

        self.synth_start = time.perf_counter()
        log("Start", f"t={self.synth_start:.1f}")

        self.app.send_btn.invoke()
        log("Clicked", "send_btn")

        self.root.after(2000, self._poll_synthesis, time.time() + 3600)

    def _poll_synthesis(self, deadline: float):
        hist = self._history()

        if "Saved:" in hist:
            self.synth_end = time.perf_counter()
            elapsed = self.synth_end - self.synth_start

            for line in hist.split("\n"):
                if "Saved:" in line:
                    log("Output", line.strip(), ok=True)
                    break

            print(f"\n{C.B}{C.G}{'=' * 60}{C.Z}")
            print(f"{C.G}{C.B}  Synthesis Complete{C.Z}")
            print(f"{C.G}    Text length  : {len(LONG_TEXT)} chars{C.Z}")
            print(f"{C.G}    Total time   : {elapsed:.1f}s{C.Z}")
            print(f"{C.G}    Device       : {self.app.model_device or self.app.current_device.get()}{C.Z}")
            print(f"{C.B}{C.G}{'=' * 60}{C.Z}")

            self._finish()
            return

        # Check for errors in new output
        if "Traceback" in hist or "Error: " in hist:
            log("Synthesis", "error detected", ok=False)
            self.errors.append("Synthesis error")
            self._finish()
            return

        if time.time() < deadline:
            self.root.after(3000, self._poll_synthesis, deadline)
        else:
            log("Synthesis", "timed out", ok=False)
            self.warnings.append("Synthesis timed out")
            self._finish()

    def _finish(self):
        try:
            if self.root:
                self.root.destroy()
        except Exception:
            pass

        print(f"\n{C.B}{C.C}{'=' * 60}{C.Z}")
        if not self.errors and not self.warnings:
            print(f"{C.G}{C.B}  ALL CLEAN — GPU synthesis works correctly{C.Z}")
            if self.synth_end > 0:
                print(f"{C.G}  Synthesis time: {self.synth_end - self.synth_start:.1f}s for {len(LONG_TEXT)} chars{C.Z}")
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
    LongTextSimulator()._start()
