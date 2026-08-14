"""Simulate users adjusting ``cfg_weight`` and text length, verifying the value
reaches ``model.generate`` without loading the real (slow) model.

The heavy dependency check / model load triggered by ``TTSApp.__init__`` is
stubbed out, and ``torchaudio`` is replaced with a mock so the synthesis worker
never writes real audio. This keeps the test fast and headless-safe.

Boundary cases (cfg_weight 0.0 and 1.0) are covered explicitly to guard the
slider extremes from crashing the synthesis path.
"""

import sys
import time
import tkinter as tk
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import gui_app  # noqa: E402


class FakeModel:
    """Records ``generate`` calls instead of running the real T3 model."""

    def __init__(self):
        self.sr = 24000
        self.calls = []

    def generate(self, text, **kwargs):
        self.calls.append({"text": text, **kwargs})
        return []


class TestCfgWeight(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tk.Tk()
        cls.root.withdraw()
        cls._patches = [
            # Skip the heavy dependency check + model load triggered by __init__.
            mock.patch.object(gui_app.TTSApp, "_check_deps_and_load", lambda self: None),
            # Stub torchaudio so the synthesis worker does not write real audio.
            mock.patch.dict(sys.modules, {"torchaudio": mock.MagicMock()}),
        ]
        for patch in cls._patches:
            patch.start()

        cls.app = gui_app.TTSApp(cls.root)
        cls.model = FakeModel()
        cls.app.model = cls.model
        cls.app.is_loading = False

    @classmethod
    def tearDownClass(cls):
        for patch in reversed(cls._patches):
            patch.stop()
        cls.root.destroy()

    def setUp(self):
        # Reset state so test order does not leak mutations between cases.
        self.app.cfg_weight.set(0.0)
        self.app.cfg_weight_entry_var.set("0.00")
        self.app.keep_audio.set(True)
        self.app.is_synthesizing = False

    def _wait_for_call(self, target, timeout=5.0):
        deadline = time.time() + timeout
        while len(self.model.calls) < target:
            if time.time() > deadline:
                self.fail("model.generate was not called in time")
            time.sleep(0.01)

    def _send(self, text, cfg_weight=None):
        if cfg_weight is not None:
            self.app.cfg_weight.set(cfg_weight)
        self.app.input_text.delete("1.0", tk.END)
        self.app.input_text.insert("1.0", text)
        self.app.is_synthesizing = False
        n_before = len(self.model.calls)
        self.app._on_send()
        self._wait_for_call(n_before + 1)
        return self.model.calls[-1]

    def test_widgets_exist_and_default(self):
        self.assertTrue(hasattr(self.app, "cfg_weight_scale"))
        self.assertTrue(hasattr(self.app, "cfg_weight_label"))
        self.assertTrue(hasattr(self.app, "cfg_weight_entry"))
        self.assertTrue(hasattr(self.app, "cfg_weight_entry_var"))
        self.assertTrue(hasattr(self.app, "keep_audio_check"))
        self.assertTrue(hasattr(self.app, "cfg_weight_hint"))
        self.assertEqual(self.app.cfg_weight_hint.cget("text"), "CFG越高，语音合成速度越慢")
        self.assertAlmostEqual(self.app.cfg_weight.get(), 0.0)
        self.assertEqual(self.app.cfg_weight_entry_var.get(), "0.00")
        self.assertTrue(self.app.keep_audio.get())

    def test_label_updates_on_change(self):
        self.app._on_cfg_weight_change("0.8")
        self.assertEqual(self.app.cfg_weight_label.cget("text"), "0.80")
        # Slider change must also refresh the numeric entry readout.
        self.assertEqual(self.app.cfg_weight_entry_var.get(), "0.80")

    def test_cfg_weight_reaches_generate(self):
        # (cfg_weight, text) spanning the slider range and varied text lengths.
        cases = [
            (0.25, "你好世界"),
            (0.5, "今天天气真不错啊"),
            (0.75, "人工智能技术正在改变世界，让生活更加便捷美好。"),
        ]
        for cfg, text in cases:
            call = self._send(text, cfg_weight=cfg)
            self.assertEqual(call["text"], text)
            self.assertAlmostEqual(call["cfg_weight"], cfg)
            self.assertEqual(call["language_id"], "zh")
            self.assertEqual(call["n_cfm_timesteps"], 2)

    def test_cfg_weight_zero_boundary(self):
        text = "边界值测试零"
        call = self._send(text, cfg_weight=0.0)
        self.assertEqual(call["text"], text)
        self.assertEqual(call["cfg_weight"], 0.0)

    def test_cfg_weight_one_boundary(self):
        text = "边界值测试一"
        call = self._send(text, cfg_weight=1.0)
        self.assertEqual(call["text"], text)
        self.assertEqual(call["cfg_weight"], 1.0)

    def test_entry_input_updates_value_and_generate(self):
        # Simulate a user typing a value into the entry box and confirming it.
        text = "直接输入数值测试"
        for raw in ("0.30", "0.75"):
            self.app.cfg_weight_entry_var.set(raw)
            self.app._on_cfg_weight_entry()
            self.assertAlmostEqual(self.app.cfg_weight.get(), float(raw))
            self.assertEqual(self.app.cfg_weight_label.cget("text"), raw)
            call = self._send(text)
            self.assertAlmostEqual(call["cfg_weight"], float(raw))

    def test_entry_clamps_out_of_range(self):
        self.app.cfg_weight_entry_var.set("2.5")
        self.app._on_cfg_weight_entry()
        self.assertEqual(self.app.cfg_weight.get(), 1.0)
        self.assertEqual(self.app.cfg_weight_entry_var.get(), "1.00")

        self.app.cfg_weight_entry_var.set("-1.0")
        self.app._on_cfg_weight_entry()
        self.assertEqual(self.app.cfg_weight.get(), 0.0)
        self.assertEqual(self.app.cfg_weight_entry_var.get(), "0.00")

    def test_entry_reverts_invalid_input(self):
        self.app.cfg_weight.set(0.6)
        self.app.cfg_weight_entry_var.set("abc")
        self.app._on_cfg_weight_entry()
        self.assertAlmostEqual(self.app.cfg_weight.get(), 0.6)
        self.assertEqual(self.app.cfg_weight_entry_var.get(), "0.60")

    def test_drag_slider_flows_to_generate(self):
        # Simulate a user dragging the slider: set() updates the linked var and
        # fires the command callback that refreshes the readout label.
        text = "拖动滑杆测试"
        for target in (0.0, 0.3, 1.0):
            self.app.cfg_weight_scale.set(target)
            self.assertAlmostEqual(self.app.cfg_weight.get(), target)
            self.assertEqual(
                self.app.cfg_weight_label.cget("text"), f"{target:.2f}"
            )
            # The numeric entry must follow the slider as well.
            self.assertEqual(self.app.cfg_weight_entry_var.get(), f"{target:.2f}")
            call = self._send(text)
            self.assertAlmostEqual(call["cfg_weight"], target)


if __name__ == "__main__":
    unittest.main()
