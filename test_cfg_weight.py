"""Simulate users adjusting ``cfg_weight`` and text length, verifying the value
reaches ``model.generate`` without loading the real (slow) model.

The heavy dependency check / model load triggered by ``TTSApp.__init__`` is
stubbed out, and ``torchaudio`` is replaced with a mock so the synthesis worker
never writes real audio. This keeps the test fast and headless-safe.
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
        self.app.cfg_weight.set(0.5)
        self.app.is_synthesizing = False

    def _wait_for_call(self, target, timeout=5.0):
        deadline = time.time() + timeout
        while len(self.model.calls) < target:
            if time.time() > deadline:
                self.fail("model.generate was not called in time")
            time.sleep(0.01)

    def _send(self, cfg_weight, text):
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
        self.assertAlmostEqual(self.app.cfg_weight.get(), 0.5)

    def test_label_updates_on_change(self):
        self.app._on_cfg_weight_change("0.8")
        self.assertEqual(self.app.cfg_weight_label.cget("text"), "0.80")

    def test_cfg_weight_reaches_generate(self):
        # (cfg_weight, text) spanning the slider range and varied text lengths.
        cases = [
            (0.0, "你好"),
            (0.25, "你好世界"),
            (0.5, "今天天气真不错啊"),
            (0.75, "人工智能技术正在改变世界，让生活更加便捷美好。"),
            (1.0, "这是一个用于测试cfg权重参数在不同文本长度下表现的长文本示例，"
                   "包含了多个句子以及足够的字符数量来验证参数传递的正确性。"),
        ]
        for cfg, text in cases:
            call = self._send(cfg, text)
            self.assertEqual(call["text"], text)
            self.assertAlmostEqual(call["cfg_weight"], cfg)
            self.assertEqual(call["language_id"], "zh")
            self.assertEqual(call["n_cfm_timesteps"], 5)


if __name__ == "__main__":
    unittest.main()
