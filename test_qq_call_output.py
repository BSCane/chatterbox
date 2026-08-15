"""Tests for the TTS-to-virtual-microphone (QQ call) feature.

Covers the pure helpers and the two new modules (``mic_player`` / ``audio_router``)
without requiring real VoiceMeeter / sounddevice / pycaw hardware, then simulates
the GUI toggle + send flow with a mocked model to prove the audio actually reaches
the virtual-mic player.
"""

import os
import sys
import time
import tkinter as tk
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import audio_router  # noqa: E402
import gui_app  # noqa: E402
import mic_player  # noqa: E402


# --------------------------------------------------------------------------- #
# Fakes shared across tests
# --------------------------------------------------------------------------- #

class FakeTensor:
    """Minimal torch-like tensor so wav_to_samples works without torch."""

    def __len__(self):
        return 3

    def detach(self):
        return self

    def cpu(self):
        return self

    def float(self):
        return self

    def numpy(self):
        return np.array([0.1, -0.2, 0.3], dtype=np.float32)


class FakeModel:
    """Records generate() and returns a fake tensor instead of real audio."""

    sr = 24000

    def __init__(self):
        self.calls = []

    def generate(self, text, **kwargs):
        self.calls.append({"text": text, **kwargs})
        return FakeTensor()


class FakeVMStrip:
    def __init__(self):
        self.B1 = False
        self.A1 = False


class FakeVMBus:
    def __init__(self):
        self.mute = False


class FakeVM:
    """Mimics voicemeeterlib remote object surface used by AudioRouter."""

    def __init__(self, kind="basic"):
        self.strip = [FakeVMStrip(), FakeVMStrip(), FakeVMStrip()]
        self.bus = [FakeVMBus(), FakeVMBus()]
        self.applied = []
        self.logged_out = False
        self.kind = types.SimpleNamespace(phys_in=2, phys_out=1)
        self.type = kind

    def login(self):
        pass

    def logout(self):
        self.logged_out = True

    def apply(self, mapping):
        self.applied.append(mapping)


class FakeDevice:
    def __init__(self, name, device_id):
        self.FriendlyName = name
        self.id = device_id

    def GetId(self):
        return self.id


class FakeAudioUtilities:
    """Mimics pycaw AudioUtilities used by AudioRouter."""

    def __init__(self):
        self.render = [FakeDevice("VoiceMeeter Input (VAIO)", "vaio_id")]
        self.capture = [FakeDevice("VoiceMeeter Out B1", "b1_id")]
        self.mic = FakeDevice("Microphone (USB)", "mic_id")
        self.set_default_calls = []

    def GetAllDevices(self, flow, state):
        return self.render if flow == 1 else self.capture

    def GetMicrophone(self):
        return self.mic

    def SetDefaultDevice(self, device_id, roles=None):
        self.set_default_calls.append((device_id, roles))


class FakeEDataFlow:
    eRender = mock.MagicMock(value=1)
    eCapture = mock.MagicMock(value=2)


class FakeDEVICE_STATE:
    ACTIVE = mock.MagicMock(value=1)


class FakeERole:
    eConsole = 1
    eMultimedia = 2
    eCommunications = 3


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #

class TestPureHelpers(unittest.TestCase):
    def test_match_vaio_device(self):
        devices = [
            {"name": "Speakers", "max_output_channels": 2},
            {"name": "VoiceMeeter Input (VAIO)", "max_output_channels": 8},
            {"name": "VoiceMeeter Aux Input", "max_output_channels": 8},
        ]
        self.assertEqual(mic_player.match_vaio_device(devices), 1)

    def test_match_vaio_device_none(self):
        self.assertIsNone(mic_player.match_vaio_device([]))
        self.assertIsNone(mic_player.match_vaio_device(
            [{"name": "Speakers", "max_output_channels": 2}]
        ))

    def test_match_playback_and_recording_names(self):
        self.assertTrue(audio_router.match_vaio_playback_name("VoiceMeeter Input (VAIO)"))
        self.assertFalse(audio_router.match_vaio_playback_name("VoiceMeeter Aux Input"))
        self.assertTrue(audio_router.match_b1_recording_name("VoiceMeeter Out B1"))
        self.assertFalse(audio_router.match_b1_recording_name("VoiceMeeter Out B2"))

    def test_vaio_playback_scoring(self):
        self.assertEqual(audio_router.score_vaio_playback("VoiceMeeter Input (VAIO)"), 100)
        self.assertEqual(audio_router.score_vaio_playback("VoiceMeeter VAIO3 Input"), -1)
        self.assertEqual(audio_router.score_vaio_playback("VoiceMeeter Aux Input"), -1)
        self.assertEqual(audio_router.score_vaio_playback("Speakers"), -1)
        self.assertEqual(audio_router.score_vaio_playback("VoiceMeeter In 1"), -1)

    def test_b1_recording_scoring(self):
        self.assertEqual(audio_router.score_b1_recording("VoiceMeeter Out B1"), 100)
        self.assertEqual(audio_router.score_b1_recording("VoiceMeeter Out B2"), -1)
        self.assertEqual(audio_router.score_b1_recording("VoiceMeeter Aux Output"), -1)
        self.assertEqual(audio_router.score_b1_recording("Microphone (USB)"), -1)
        # "Out 1" mirrors hardware bus A1, so it is not the B1 microphone.
        self.assertEqual(audio_router.score_b1_recording("VoiceMeeter Out 1"), -1)
        # Legacy bare "Output" naming is a weak but valid fallback.
        self.assertEqual(audio_router.score_b1_recording("VoiceMeeter Output"), 10)

    def test_wav_to_samples_normalizes(self):
        samples = mic_player.wav_to_samples(FakeTensor())
        self.assertEqual(samples.shape, (3,))
        self.assertEqual(samples.dtype, np.float32)
        self.assertAlmostEqual(float(np.max(np.abs(samples))), 1.0)

    def test_routing_snapshot_roundtrip(self):
        snap = audio_router.RoutingSnapshot(
            vm_strip0_b1=True,
            vm_vaio_b1=True,
            vm_vaio_a1=True,
            vm_bus_b1_mute=False,
            windows_rec_id="mic_id",
        )
        restored = audio_router.RoutingSnapshot.from_json(snap.to_json())
        self.assertEqual(restored, snap)

    def test_sanitize_audio_prefix(self):
        self.assertEqual(gui_app.sanitize_audio_prefix("你好世界"), "你好世界")
        self.assertEqual(gui_app.sanitize_audio_prefix('a/b:c*d?e"f<g>h|i'), "abcdefghi")
        self.assertEqual(gui_app.sanitize_audio_prefix("   "), "语音")
        self.assertEqual(gui_app.sanitize_audio_prefix("x" * 50), "x" * 20)

    def test_build_output_path_uses_text_and_time_without_year(self):
        from datetime import datetime
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(gui_app, "OUTPUT_DIR", Path(tmp)):
                path = gui_app._build_output_path(
                    "你好世界", now=datetime(2026, 8, 15, 7, 30, 45)
                )
        self.assertEqual(path.name, "你好世界_0815_073045.wav")
        # The timestamp keeps month/day + hour/min/sec (4+6 digits) only.
        self.assertNotRegex(path.name, r"20260815")

    def test_build_output_path_avoids_collision(self):
        from datetime import datetime
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            (out_dir / "你好_0101_000000.wav").write_bytes(b"x")
            with mock.patch.object(gui_app, "OUTPUT_DIR", out_dir):
                path = gui_app._build_output_path("你好", now=datetime(2026, 1, 1, 0, 0, 0))
        self.assertEqual(path.name, "你好_0101_000000_1.wav")

    def test_load_wav_file_int16_mono(self):
        import tempfile
        import wave
        raw = np.array([0, 16000, -16000, 0], dtype=np.int16)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "t.wav"
            with wave.open(str(p), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(24000)
                wf.writeframes(raw.tobytes())
            samples, sr = mic_player.load_wav_file(p)
        self.assertEqual(sr, 24000)
        self.assertEqual(samples.dtype, np.float32)
        self.assertAlmostEqual(float(samples[1]), 16000 / 32768.0, places=5)
        self.assertAlmostEqual(float(samples[2]), -16000 / 32768.0, places=5)

    def test_load_wav_file_float32(self):
        # torchaudio.save writes IEEE-float WAV (format 3), which wave cannot
        # read but soundfile must load correctly.
        import tempfile
        import soundfile as sf
        raw = np.array([0.0, 0.5, -0.5, 0.0], dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "f.wav"
            sf.write(str(p), raw, 24000, subtype="FLOAT")
            samples, sr = mic_player.load_wav_file(p)
        self.assertEqual(sr, 24000)
        self.assertEqual(samples.dtype, np.float32)
        self.assertAlmostEqual(float(samples[1]), 0.5, places=5)
        self.assertAlmostEqual(float(samples[2]), -0.5, places=5)


# --------------------------------------------------------------------------- #
# MicPlayer (mocked sounddevice)
# --------------------------------------------------------------------------- #

class TestMicPlayer(unittest.TestCase):
    def _install_sounddevice(self, devices):
        fake_sd = mock.MagicMock()
        fake_sd.query_devices.return_value = devices
        fake_sd.OutputStream = mock.MagicMock()
        fake_sd.CallbackStop = Exception
        fake_sd.sleep = mock.MagicMock()
        patch = mock.patch.dict(sys.modules, {"sounddevice": fake_sd})
        patch.start()
        self.addCleanup(patch.stop)
        return fake_sd

    def test_discovers_vaio_device(self):
        self._install_sounddevice([
            {"name": "Speakers", "max_output_channels": 2},
            {"name": "VoiceMeeter Input (VAIO)", "max_output_channels": 8},
        ])
        player = mic_player.MicPlayer()
        self.assertTrue(player.is_available)
        self.assertEqual(player._device, 1)

    def test_play_raises_without_device(self):
        self._install_sounddevice([{"name": "Speakers", "max_output_channels": 2}])
        player = mic_player.MicPlayer()
        self.assertFalse(player.is_available)
        with self.assertRaises(RuntimeError):
            player.play(np.zeros(100, dtype=np.float32), 24000)

    def test_debug_callback_invoked(self):
        self._install_sounddevice([
            {"name": "VoiceMeeter Input (VAIO)", "max_output_channels": 8},
        ])
        messages = []
        mic_player.MicPlayer(on_debug=messages.append)
        self.assertTrue(any("VAIO device index=" in m for m in messages))


# --------------------------------------------------------------------------- #
# AudioRouter (mocked voicemeeterlib + pycaw)
# --------------------------------------------------------------------------- #

class TestAudioRouter(unittest.TestCase):
    def _install_backends(self):
        self.fake_vm = FakeVM()
        self.audio_utils = FakeAudioUtilities()

        fake_voicemeeterlib = types.ModuleType("voicemeeterlib")
        fake_voicemeeterlib.api = mock.MagicMock(return_value=self.fake_vm)

        fake_pycaw_pycaw = types.ModuleType("pycaw.pycaw")
        fake_pycaw_pycaw.AudioUtilities = self.audio_utils
        fake_pycaw_pycaw.EDataFlow = FakeEDataFlow()
        fake_pycaw_pycaw.DEVICE_STATE = FakeDEVICE_STATE()
        fake_pycaw_pycaw.ERole = FakeERole()

        fake_pycaw_pkg = types.ModuleType("pycaw")
        fake_pycaw_pkg.pycaw = fake_pycaw_pycaw

        patch = mock.patch.dict(sys.modules, {
            "voicemeeterlib": fake_voicemeeterlib,
            "pycaw": fake_pycaw_pkg,
            "pycaw.pycaw": fake_pycaw_pycaw,
        })
        patch.start()
        self.addCleanup(patch.stop)

    def test_connect_success_and_disconnect(self):
        self._install_backends()
        router = audio_router.AudioRouter()
        self.assertTrue(router.connect())
        self.assertTrue(router.is_connected())
        router.disconnect()
        self.assertFalse(router.is_connected())
        self.assertTrue(self.fake_vm.logged_out)

    def test_connect_failure(self):
        self._install_backends()
        sys.modules["voicemeeterlib"].api.side_effect = Exception("boom")
        router = audio_router.AudioRouter()
        self.assertFalse(router.connect())
        self.assertFalse(router.is_connected())

    def test_connect_autodetects_banana_edition(self):
        self._install_backends()
        # A Basic build reports the true running edition as "banana", so the
        # router must reject it and rebuild with the correct kind.
        basic_vm = FakeVM(kind="banana")
        banana_vm = FakeVM(kind="banana")
        sys.modules["voicemeeterlib"].api.side_effect = (
            lambda kind: basic_vm if kind == "basic" else banana_vm
        )
        router = audio_router.AudioRouter()
        self.assertTrue(router.connect())
        self.assertEqual(router._kind, "banana")
        self.assertTrue(basic_vm.logged_out)

    def test_connect_handles_login_failure(self):
        self._install_backends()
        self.fake_vm.login = mock.MagicMock(side_effect=Exception("login failed"))
        router = audio_router.AudioRouter()
        self.assertFalse(router.connect())
        self.assertFalse(router.is_connected())

    def test_restore_restores_strip0(self):
        self._install_backends()
        router = audio_router.AudioRouter()
        router.connect()
        self.fake_vm.strip[0].B1 = True
        snap = router.capture()
        self.assertTrue(snap.vm_strip0_b1)
        self.fake_vm.strip[0].B1 = False
        router.restore(snap)
        self.assertIn("strip-0", self.fake_vm.applied[-1])
        self.assertTrue(self.fake_vm.applied[-1]["strip-0"]["B1"])

    def test_enable_and_restore_routing(self):
        self._install_backends()
        router = audio_router.AudioRouter()
        router.connect()
        snap = router.capture()

        router.enable_tts_to_mic()
        self.assertTrue(self.fake_vm.applied)
        self.assertIn("strip-2", self.fake_vm.applied[-1])
        self.assertEqual(self.audio_utils.set_default_calls[-1][0], "b1_id")

        router.restore(snap)
        self.assertEqual(self.audio_utils.set_default_calls[-1][0], "mic_id")

    def test_debug_callback_invoked(self):
        self._install_backends()
        messages = []
        router = audio_router.AudioRouter(on_debug=messages.append)
        router.connect()
        router.disconnect()
        self.assertTrue(any("connected" in m for m in messages))


# --------------------------------------------------------------------------- #
# VoiceMeeter install / process detection
# --------------------------------------------------------------------------- #

class TestVoiceMeeterDetection(unittest.TestCase):
    def test_is_voicemeeter_running_true(self):
        class Result:
            stdout = '"voicemeeter.exe","10704","Console","1","12,345 K"\n'
        self.assertTrue(audio_router.is_voicemeeter_running(
            runner=lambda *a, **k: Result()
        ))

    def test_is_voicemeeter_running_false(self):
        class Result:
            stdout = '"notepad.exe","1","Console","1","1 K"\n'
        self.assertFalse(audio_router.is_voicemeeter_running(
            runner=lambda *a, **k: Result()
        ))

    def test_is_voicemeeter_running_error(self):
        def runner(*a, **k):
            raise RuntimeError("tasklist failed")
        self.assertFalse(audio_router.is_voicemeeter_running(runner=runner))

    def test_find_voicemeeter_exe(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            vm_dir = Path(tmp) / "VB" / "Voicemeeter"
            vm_dir.mkdir(parents=True)
            (vm_dir / "voicemeeter_x64.exe").write_text("")
            (vm_dir / "VoicemeeterRemote.dll").write_text("")
            with mock.patch.object(audio_router, "_VM_INSTALL_ROOTS", (str(Path(tmp) / "VB"),)):
                found = audio_router.find_voicemeeter_exe()
            self.assertIsNotNone(found)
            self.assertTrue(found.lower().endswith("voicemeeter_x64.exe"))

    def test_find_voicemeeter_exe_missing(self):
        with mock.patch.object(
            audio_router, "_VM_INSTALL_ROOTS", (r"C:\__no_such_dir__",)
        ):
            self.assertIsNone(audio_router.find_voicemeeter_exe())

    def test_start_voicemeeter(self):
        popen_calls = []
        self.assertTrue(audio_router.start_voicemeeter(
            exe_path=r"C:\VB\voicemeeter.exe",
            popen=lambda cmd: popen_calls.append(cmd),
        ))
        self.assertEqual(popen_calls, [[r"C:\VB\voicemeeter.exe"]])

    def test_start_voicemeeter_no_exe(self):
        with mock.patch.object(audio_router, "find_voicemeeter_exe", return_value=None):
            self.assertFalse(audio_router.start_voicemeeter())


# --------------------------------------------------------------------------- #
# GUI simulation (mocked model + mocked router/player)
# --------------------------------------------------------------------------- #

class TestMicOutputGui(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tk.Tk()
        cls.root.withdraw()
        cls._patches = [
            mock.patch.object(gui_app.TTSApp, "_check_deps_and_load", lambda self: None),
            mock.patch.dict(sys.modules, {"torchaudio": mock.MagicMock()}),
            mock.patch.object(gui_app, "_missing_mic_dependencies", return_value=[]),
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
        self.app.output_to_mic.set(False)
        self.app.mic_router = None
        self.app.mic_player = None
        self.app.is_synthesizing = False
        self.app.keep_audio.set(True)

    def _wait_until(self, cond, timeout=5.0):
        deadline = time.time() + timeout
        while not cond():
            if time.time() > deadline:
                self.fail("condition not met in time")
            time.sleep(0.01)

    def test_toggle_enable_then_disable(self):
        fake_router = mock.MagicMock()
        fake_router.connect.return_value = True
        fake_player = mock.MagicMock()
        fake_player.is_available = True

        self.app.mic_router = fake_router
        self.app.mic_player = fake_player

        # Enable
        self.app._on_toggle_mic()
        self.assertTrue(self.app.output_to_mic.get())
        self.assertEqual(self.app.btn_mic.cget("text"), "麦克风输出：开")
        fake_router.connect.assert_called_once()
        fake_router.capture.assert_called_once()
        fake_router.save_snapshot.assert_called_once()
        fake_router.enable_tts_to_mic.assert_called_once()

        # Disable
        self.app._on_toggle_mic()
        self.assertFalse(self.app.output_to_mic.get())
        self.assertEqual(self.app.btn_mic.cget("text"), "麦克风输出：关")
        fake_player.stop.assert_called_once()
        fake_router.restore.assert_called_once()
        fake_router.disconnect.assert_called_once()

    def test_enable_mic_missing_deps(self):
        with mock.patch.object(
            gui_app, "_missing_mic_dependencies",
            return_value=["sounddevice", "voicemeeterlib"],
        ):
            with mock.patch.object(gui_app.messagebox, "showwarning") as warn:
                self.app._on_toggle_mic()
        self.assertFalse(self.app.output_to_mic.get())
        warn.assert_called_once()

    def test_send_plays_to_mic(self):
        fake_player = mock.MagicMock()
        fake_player.is_available = True
        self.app.mic_player = fake_player
        self.app.output_to_mic.set(True)

        self.app.input_text.delete("1.0", tk.END)
        self.app.input_text.insert("1.0", "你好世界")
        self.app._on_send()

        self._wait_until(lambda: fake_player.play.called)
        args, kwargs = fake_player.play.call_args
        samples, sr = args
        self.assertEqual(sr, 24000)
        self.assertAlmostEqual(float(np.max(np.abs(samples))), 1.0)
        # keep_audio defaults to True, but the cleanup callback is still wired.
        self.assertIsNotNone(kwargs.get("on_finished"))

        # model.generate must still carry the fast-path params
        self.assertTrue(self.model.calls)
        self.assertEqual(self.model.calls[-1]["n_cfm_timesteps"], 2)

    def test_send_does_not_play_when_disabled(self):
        fake_player = mock.MagicMock()
        fake_player.is_available = True
        self.app.mic_player = fake_player
        self.app.output_to_mic.set(False)

        self.app.input_text.delete("1.0", tk.END)
        self.app.input_text.insert("1.0", "你好世界")
        self.app._on_send()

        self._wait_until(lambda: len(self.model.calls) >= 1)
        time.sleep(0.1)
        fake_player.play.assert_not_called()

    def test_keep_audio_check_exists_and_default(self):
        self.assertTrue(hasattr(self.app, "keep_audio_check"))
        self.assertTrue(self.app.keep_audio.get())
        self.assertEqual(self.app.keep_audio_check.cget("text"), "保留音频文件")

    def test_on_synth_done_history_messages(self):
        with mock.patch.object(self.app.input_text, "focus_set"):
            self.app._on_synth_done("tts_test.wav", keep_audio=True)
            self.app._on_synth_done("tts_test.wav", keep_audio=False)
        history = self.app.history_text.get("1.0", tk.END)
        self.assertIn("已保存：tts_test.wav", history)
        self.assertIn("已合成（未保留文件）", history)

    def test_audio_history_refresh_sorted(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            older = out_dir / "旧语音_0101_000000.wav"
            newer = out_dir / "新语音_0202_000000.wav"
            older.write_bytes(b"x")
            newer.write_bytes(b"x")
            os.utime(older, (1_000_000, 1_000_000))
            os.utime(newer, (2_000_000, 2_000_000))
            with mock.patch.object(gui_app, "OUTPUT_DIR", out_dir):
                self.app._refresh_audio_history()
            items = list(self.app.audio_list.get(0, tk.END))
            self.assertEqual(items, ["旧语音_0101_000000", "新语音_0202_000000"])
            self.assertEqual(
                [p.name for p in self.app._audio_files],
                ["旧语音_0101_000000.wav", "新语音_0202_000000.wav"],
            )

    def test_audio_history_play_file_when_mic_ready(self):
        import tempfile
        import wave
        fake_player = mock.MagicMock()
        fake_router = mock.MagicMock()
        fake_router.is_connected.return_value = True
        self.app.mic_player = fake_player
        self.app.mic_router = fake_router
        self.app.output_to_mic.set(True)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "a.wav"
            with wave.open(str(p), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(24000)
                wf.writeframes(np.zeros(10, dtype=np.int16).tobytes())
            self.app._play_audio_file(p)

        fake_player.play.assert_called_once()
        args, _ = fake_player.play.call_args
        self.assertEqual(args[1], 24000)

    def test_audio_history_play_file_enables_mic_when_off(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "a.wav"
            p.write_bytes(b"fake")
            self.app.output_to_mic.set(False)
            self.app.mic_player = None
            self.app.mic_router = None
            with mock.patch.object(self.app, "_enable_mic_output") as enable:
                self.app._play_audio_file(p)
        enable.assert_called_once()

    def test_delete_selected_audio_removes_file(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            target = out_dir / "待删除_0101_000000.wav"
            target.write_bytes(b"x")
            with mock.patch.object(gui_app, "OUTPUT_DIR", out_dir):
                self.app._refresh_audio_history()
                with mock.patch.object(self.app.audio_list, "curselection", return_value=(0,)):
                    with mock.patch("gui_app.messagebox.askyesno", return_value=True):
                        self.app._delete_selected_audio()
            self.assertFalse(target.exists())
        self.assertEqual(list(self.app.audio_list.get(0, tk.END)), [])
        self.assertIn("已删除", self.app.history_text.get("1.0", tk.END))

    def test_delete_selected_audio_cancel_keeps_file(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            target = out_dir / "保留_0101_000000.wav"
            target.write_bytes(b"x")
            with mock.patch.object(gui_app, "OUTPUT_DIR", out_dir):
                self.app._refresh_audio_history()
                with mock.patch.object(self.app.audio_list, "curselection", return_value=(0,)):
                    with mock.patch("gui_app.messagebox.askyesno", return_value=False):
                        self.app._delete_selected_audio()
            self.assertTrue(target.exists())
        self.assertEqual(list(self.app.audio_list.get(0, tk.END)), ["保留_0101_000000"])

    def test_delete_selected_audio_no_selection(self):
        with mock.patch("gui_app.messagebox.askyesno") as ask:
            self.app._delete_selected_audio()
        ask.assert_not_called()

    def _run_send_with_fake_save(self, tmp_dir, keep_audio, output_to_mic, mic_player):
        captured = {}

        def fake_save(filepath, wav, sr):
            p = Path(filepath)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"fake wav")
            captured["path"] = p

        self.app.keep_audio.set(keep_audio)
        self.app.output_to_mic.set(output_to_mic)
        self.app.mic_player = mic_player

        patches = [
            mock.patch.object(gui_app, "OUTPUT_DIR", Path(tmp_dir)),
            mock.patch("torchaudio.save", side_effect=fake_save),
        ]
        for p in patches:
            p.start()

        self.app.input_text.delete("1.0", tk.END)
        self.app.input_text.insert("1.0", "你好世界")
        self.app._on_send()

        # Patches stay active until the caller finishes waiting on the worker.
        return captured, patches

    def test_send_not_keeping_deletes_after_playback(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            fake_player = mock.MagicMock()
            fake_player.is_available = True
            captured, patches = self._run_send_with_fake_save(
                tmp, keep_audio=False, output_to_mic=True, mic_player=fake_player
            )
            try:
                self._wait_until(lambda: fake_player.play.called)
                path = captured["path"]
                # File must still exist until playback finishes.
                self.assertTrue(path.exists())
                on_finished = fake_player.play.call_args.kwargs.get("on_finished")
                self.assertIsNotNone(on_finished)

                on_finished()
                self.assertFalse(path.exists())
            finally:
                for p in reversed(patches):
                    p.stop()

    def test_send_not_keeping_without_mic_deletes_immediately(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            captured, patches = self._run_send_with_fake_save(
                tmp, keep_audio=False, output_to_mic=False, mic_player=None
            )
            try:
                self._wait_until(lambda: "path" in captured and not captured["path"].exists())
            finally:
                for p in reversed(patches):
                    p.stop()


if __name__ == "__main__":
    unittest.main()
