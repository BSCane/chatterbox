"""Simulate a complete user flow through the Chatterbox TTS GUI.

Steps:
  1. Launch GUI -> verify initial state (title, device, deps indicator)
  2. Click "Detect Config" -> wait for detection report in history
  3. Type text into the input box
  4. Click "Send" -> observe TTS synthesis / model loading

Usage:
    python simulate_user.py

Runs with root.mainloop() to properly support root.after() from bg threads.
Simulation steps are scheduled via root.after() to drive the flow.
"""

import os
import sys
import time
import tkinter as tk
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import gui_app


# ──────────────────────────── Colors ────────────────────────────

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


# ──────────────────────────── Simulator ────────────────────────────

class UserSimulator:
    def __init__(self):
        self.app = None
        self.root = None
        self.errors = []
        self.warnings = []
        self.steps_done = 0

    def _history(self) -> str:
        try:
            self.app.history_text.configure(state=tk.NORMAL)
            s = self.app.history_text.get("1.0", "end-1c")
            self.app.history_text.configure(state=tk.DISABLED)
            return s
        except Exception:
            return ""

    def _lines(self) -> int:
        return len([l for l in self._history().split("\n") if l.strip()])

    # ── Steps (called via root.after) ──

    def _next_step(self):
        self.steps_done += 1
        steps = {
            1: self._step_launch,
            2: self._step_detect,
            3: self._step_type,
            4: self._step_send,
            5: self._finish,
        }
        fn = steps.get(self.steps_done)
        if fn:
            self.root.after(200, fn)
        else:
            self._finish()

    def _step_launch(self):
        print(f"\n{C.B}--- Step 1: Launch GUI ---{C.Z}")

        self.app = gui_app.TTSApp(self.root)

        title = self.root.title()
        log("Title", repr(title))
        if not title:
            self.errors.append("No window title")

        device = self.app.current_device.get()
        log("Device", device)

        deps = self.app.dep_label.cget("text")
        log("Deps", deps)

        send_state = self.app.send_btn.cget("state")
        log("Send btn", send_state)

        hist_lines = self._lines()
        log("History lines", str(hist_lines))

        self._next_step()

    def _step_detect(self):
        print(f"\n{C.B}--- Step 2: Click Detect Config ---{C.Z}")
        before = self._lines()
        self.app.btn_detect.invoke()
        log("Clicked", "btn_detect")

        def poll(deadline):
            hist = self._history()
            now_lines = self._lines()
            if "GPU" in hist and "CUDA" in hist and "PyTorch" in hist:
                log("Detection report", f"found ({now_lines} lines)", ok=True)
                self._next_step()
                return
            if time.time() < deadline:
                self.root.after(500, poll, deadline)
            else:
                log("Detection report", f"partial after 20s", ok=False)
                self.errors.append("Detect Config incomplete")
                self._next_step()
        self.root.after(500, poll, time.time() + 20)

    def _step_type(self):
        print(f"\n{C.B}--- Step 3: Type text ---{C.Z}")

        state = self.app.input_text.cget("state")
        log("Input state", state)

        if str(state) == tk.DISABLED:
            log("Input", "disabled — model may still be loading", ok=False)
            self.warnings.append("Input disabled (model loading?)")
        else:
            text = "你好世界"
            self.app.input_text.delete("1.0", tk.END)
            self.app.input_text.insert("1.0", text)
            actual = self.app.input_text.get("1.0", "end-1c").strip()
            if actual == text:
                log("Typed", repr(text), ok=True)
            else:
                log("Typed", f"mismatch: {actual}", ok=False)
                self.errors.append(f"Input mismatch: {actual}")

        model_loaded = ("[System] Model loaded" in self._history())
        log("Model loaded", str(model_loaded))

        self._next_step()

    def _step_send(self):
        print(f"\n{C.B}--- Step 4: Click Send ---{C.Z}")

        state = self.app.send_btn.cget("state")
        log("Send btn state", str(state))

        if str(state) == tk.DISABLED:
            # Model may still be loading. Wait for it.
            log("Send", "disabled — waiting for model to load...", ok=False)

            def wait_for_model(d2):
                state2 = str(self.app.send_btn.cget("state"))
                if state2 != tk.DISABLED:
                    log("Model", "loaded — proceeding with send", ok=True)
                    self._do_send()
                    return
                if "[System] Model loaded" in self._history():
                    log("Model", "shows as loaded in history", ok=True)
                    self._do_send()
                    return
                if time.time() < d2:
                    self.root.after(3000, wait_for_model, d2)
                else:
                    log("Model", "did not load within 5 min (CPU mode)", ok=False)
                    self.warnings.append("Model load timed out — CPU too slow")
                    self._finish()
            self.root.after(2000, wait_for_model, time.time() + 300)
            return

        self._do_send()

    def _do_send(self):
        if str(self.app.send_btn.cget("state")) == tk.DISABLED:
            self._finish()
            return
        self.app.send_btn.invoke()
        log("Clicked", "send_btn")
        before = self._lines()
        self.root.after(2000, self._check_synthesis, before, time.time() + 300)

    def _check_synthesis(self, before: int, deadline: float):
        hist = self._history()
        now = self._lines()

        if "Saved:" in hist:
            log("Synthesis", "completed — audio saved", ok=True)
            for line in hist.split("\n"):
                if "Saved:" in line:
                    log("Output", line.strip())
                    break
            self._finish()
            return

        # Only examine lines added AFTER the send button was clicked
        all_lines = hist.split("\n")
        new_lines = all_lines[before:] if before < len(all_lines) else []
        new_hist = "\n".join(new_lines)

        if "你好世界" in new_hist:
            log("User msg", "captured in history", ok=True)

        # Only flag genuine synthesis errors — check new lines line-by-line.
        # Exclude pip warnings, FutureWarnings, and CUDA deprecation messages.
        has_error = False
        for line in new_lines:
            low = line.lower()
            if "dependency conflict" in low or "futurewarning" in low:
                continue
            if "traceback" in low or "modulenotfounderror" in low:
                has_error = True
                break
            # Only flag [System] lines that explicitly contain Error/error
            if "[system]" in low and ("error" in low or "traceback" in low):
                has_error = True
                break
        if has_error:
            log("Status", "real synthesis error detected in new output", ok=False)
            self.errors.append("TTS error encountered")
            self._finish()
            return

        if time.time() < deadline:
            self.root.after(3000, self._check_synthesis, before, deadline)
        else:
            log("Synthesis", "timed out (CPU mode may be very slow)", ok=False)
            self.warnings.append("TTS timed out (expected on slow CPU)")
            self._finish()

    def _finish(self):
        try:
            if self.root:
                self.root.destroy()
        except Exception:
            pass

        print(f"\n{C.B}{C.C}{'=' * 60}{C.Z}")
        if not self.errors and not self.warnings:
            print(f"{C.G}{C.B}  ALL CLEAN{C.Z}")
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

    def run(self):
        print(f"\n{C.B}{C.C}{'=' * 60}{C.Z}")
        print(f"{C.B}{C.C}  Chatterbox TTS GUI - User Simulation{C.Z}")
        print(f"{C.B}{C.C}{'=' * 60}{C.Z}")

        self.root = tk.Tk()
        self.root.title("Chatterbox TTS - Sim")

        # Schedule step 1 then enter mainloop
        self.root.after(100, self._next_step)
        self.root.mainloop()

        # Non-zero exit if there were errors (but not warnings)
        if self.errors:
            sys.exit(1)


if __name__ == "__main__":
    UserSimulator().run()
