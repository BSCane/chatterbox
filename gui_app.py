"""Chatterbox Chinese TTS GUI application."""

import os
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk

import torchaudio as ta
from chatterbox.mtl_tts import ChatterboxMultilingualTTS

# ---- Constants ----
OUTPUT_DIR = Path(__file__).parent / "temp_audio"
WINDOW_TITLE = "Chatterbox TTS - Chinese"
WINDOW_SIZE = "600x450"


class TTSApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(WINDOW_TITLE)
        self.root.geometry(WINDOW_SIZE)
        self.root.resizable(True, True)

        self.model = None
        self.is_loading = False
        self.is_synthesizing = False

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        self._build_ui()
        self._load_model()

    # ---- UI Construction ----

    def _build_ui(self):
        # Top frame: status
        status_frame = ttk.Frame(self.root, padding=(10, 8))
        status_frame.pack(fill=tk.X)
        self.status_label = ttk.Label(status_frame, text="Initializing...", foreground="gray")
        self.status_label.pack(anchor=tk.W)
        self.progress = ttk.Progressbar(status_frame, mode="indeterminate")

        # Chat display area (read-only history)
        history_frame = ttk.LabelFrame(self.root, text="History", padding=(10, 5))
        history_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(5, 0))
        self.history_text = tk.Text(
            history_frame, height=12, wrap=tk.WORD, state=tk.DISABLED,
            font=("Microsoft YaHei", 10)
        )
        history_scroll = ttk.Scrollbar(history_frame, command=self.history_text.yview)
        self.history_text.configure(yscrollcommand=history_scroll.set)
        self.history_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        history_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        # Input area
        input_frame = ttk.LabelFrame(self.root, text="Input Text", padding=(10, 5))
        input_frame.pack(fill=tk.BOTH, padx=10, pady=5)
        self.input_text = tk.Text(
            input_frame, height=4, wrap=tk.WORD,
            font=("Microsoft YaHei", 11)
        )
        self.input_text.pack(fill=tk.BOTH, expand=True)
        self.input_text.bind("<Return>", self._on_enter_key)
        self.input_text.bind("<Control-Return>", self._on_enter_key)

        # Send button
        btn_frame = ttk.Frame(self.root, padding=(10, 0, 10, 10))
        btn_frame.pack(fill=tk.X)
        self.send_btn = ttk.Button(
            btn_frame, text="Send", command=self._on_send, state=tk.DISABLED
        )
        self.send_btn.pack(side=tk.RIGHT, ipadx=20)

        # Focus input on start
        self.input_text.focus_set()

    # ---- Model Loading ----

    def _load_model(self):
        self.is_loading = True
        self._set_ui_state(loading=True)

        def _worker():
            try:
                os.environ["PKUSEG_HOME"] = str(Path(__file__).parent / ".pkuseg")
                device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
                self.model = ChatterboxMultilingualTTS.from_pretrained(
                    device=device, t3_model="v3"
                )
                self.root.after(0, self._on_model_loaded, device)
            except Exception as e:
                self.root.after(0, self._on_model_error, str(e))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_model_loaded(self, device: str):
        self.is_loading = False
        self._set_ui_state(ready=True, status_text=f"Ready (device: {device})")
        self._append_history("System", "Model loaded. Enter Chinese text and click Send.\n")

    def _on_model_error(self, error_msg: str):
        self.is_loading = False
        self._set_ui_state(ready=False, status_text="Error loading model")
        messagebox.showerror("Model Error", f"Failed to load model:\n{error_msg}")

    # ---- TTS Synthesis ----

    def _on_send(self):
        text = self.input_text.get("1.0", "end-1c").strip()
        if not text:
            return

        if self.is_synthesizing:
            messagebox.showwarning("Busy", "Still processing previous request. Please wait.")
            return

        self._append_history("You", text)
        self.input_text.delete("1.0", tk.END)

        self.is_synthesizing = True
        self._set_ui_state(synthesizing=True, status_text=f"Synthesizing: {text[:30]}...")
        self._append_history("System", "Synthesizing...")

        def _worker():
            try:
                wav = self.model.generate(text, language_id="zh")
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:17]
                out_path = OUTPUT_DIR / f"tts_{timestamp}.wav"
                ta.save(str(out_path), wav, self.model.sr)
                self.root.after(0, self._on_synth_done, str(out_path))
            except Exception as e:
                self.root.after(0, self._on_synth_error, str(e))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_synth_done(self, path: str):
        self.is_synthesizing = False
        self._set_ui_state(ready=True, status_text="Ready")
        fname = Path(path).name
        self._append_history("System", f"Saved: {fname}")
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
