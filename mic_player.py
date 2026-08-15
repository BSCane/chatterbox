"""Play a numpy waveform into the VoiceMeeter VAIO virtual input device.

The heavy ``sounddevice`` dependency is imported lazily so this module can be
imported (and unit-tested) even when sounddevice is not installed. Device
matching is factored into a pure function so it can be tested without any
audio backend.

Debug interface: every class accepts ``debug`` (enable logging) and
``on_debug`` (a callback receiving human-readable debug lines), so callers can
observe internal decisions without touching the logging configuration.
"""

from __future__ import annotations

import threading
from typing import Callable, Optional

import numpy as np

from audio_router import score_vaio_playback
from logger_config import get_logger

log = get_logger("mic_player")


def match_vaio_device(devices) -> Optional[int]:
    """Return the index of the VoiceMeeter VAIO render device in ``devices``.

    ``devices`` is a list of dicts as returned by ``sounddevice.query_devices()``.
    Returns None when no matching device is found. The device with the highest
    VAIO score wins, so AUX/VAIO3 devices are never selected.
    """
    best_index: Optional[int] = None
    best_score = -1
    for i, d in enumerate(devices):
        if d.get("max_output_channels", 0) <= 0:
            continue
        score = score_vaio_playback(d.get("name", ""))
        if score > best_score:
            best_score = score
            best_index = i
    return best_index


def wav_to_samples(wav) -> np.ndarray:
    """Convert a torch wav tensor to a normalized mono float32 numpy array.

    The result is squeezed to 1-D and normalized so its peak is 1.0 (values in
    [-1, 1]), ready for playback.
    """
    samples = wav.detach().cpu().float().numpy()
    if samples.ndim > 1:
        samples = samples.squeeze(0) if samples.shape[0] == 1 else samples.mean(axis=0)
    samples = np.asarray(samples, dtype=np.float32)
    if samples.size:
        peak = float(np.max(np.abs(samples)))
        if peak > 1e-8:
            samples = samples / peak
    return samples


def load_wav_file(path) -> tuple[np.ndarray, int]:
    """Load a WAV file into a mono float32 array (values in [-1, 1]) and sr.

    ``torchaudio.save`` writes float32 (IEEE float) WAV files, which the stdlib
    ``wave`` module cannot read. Prefer ``soundfile`` (handles PCM and float
    WAV) and fall back to ``wave`` only when soundfile is not installed.
    """
    try:
        import soundfile as sf
        samples, sr = sf.read(str(path), dtype="float32")
    except ImportError:
        samples, sr = _load_pcm_wav(path)

    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    return np.asarray(samples, dtype=np.float32), int(sr)


def _load_pcm_wav(path) -> tuple[np.ndarray, int]:
    """Read a plain PCM WAV using only the stdlib ``wave`` module."""
    import wave

    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
        samples /= 32768.0
    elif sampwidth == 1:
        samples = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
        samples = (samples - 128.0) / 128.0
    elif sampwidth == 4:
        samples = np.frombuffer(raw, dtype=np.int32).astype(np.float32)
        samples /= 2147483648.0
    else:
        raise ValueError(f"unsupported WAV sample width: {sampwidth}")

    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)
    return np.asarray(samples, dtype=np.float32), int(sr)


class MicPlayer:
    """Play mono float32 audio to the VAIO virtual input device."""

    def __init__(
        self,
        debug: bool = False,
        on_debug: Optional[Callable[[str], None]] = None,
    ):
        self.debug = debug
        self.on_debug = on_debug
        self._device: Optional[int] = None
        self._samples: Optional[np.ndarray] = None
        self._sr: int = 24000
        self._is_playing = False
        self._on_finished: Optional[Callable[[], None]] = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._find_device()

    def _dbg(self, msg: str) -> None:
        """Emit a debug line to both the logger and the optional callback."""
        if self.debug:
            log.debug(msg)
        if self.on_debug is not None:
            self.on_debug(msg)

    def _find_device(self) -> None:
        try:
            import sounddevice as sd  # lazy import
            self._device = match_vaio_device(sd.query_devices())
        except Exception as e:
            self._device = None
            self._dbg(f"VAIO device discovery failed: {e}")
        self._dbg(f"VAIO device index={self._device}")

    @property
    def is_available(self) -> bool:
        return self._device is not None

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._is_playing

    def play(
        self,
        samples: np.ndarray,
        sr: int,
        on_finished: Optional[Callable[[], None]] = None,
    ) -> None:
        """Play a mono float32 waveform (values in [-1, 1])."""
        if self._device is None:
            raise RuntimeError("VAIO device not found")
        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim > 1:
            samples = samples.squeeze(0) if samples.shape[0] == 1 else samples.mean(axis=0)
        with self._lock:
            self._samples = samples
            self._sr = sr
            self._is_playing = True
            self._on_finished = on_finished
            self._stop.clear()
        self._dbg(f"play started: samples={len(samples)} sr={sr}")
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        import sounddevice as sd  # lazy import
        with self._lock:
            data = self._samples
            sr = self._sr
            device = self._device
        if data is None or device is None:
            return

        pos = [0]

        def callback(outdata, frames, time_info, status):
            if status or self._stop.is_set():
                raise sd.CallbackStop()
            remaining = len(data) - pos[0]
            if remaining <= 0:
                raise sd.CallbackStop()
            chunk = min(frames, remaining)
            outdata[:chunk, 0] = data[pos[0]:pos[0] + chunk]
            outdata[chunk:, 0] = 0.0
            pos[0] += chunk

        try:
            stream = sd.OutputStream(
                samplerate=sr, device=device, channels=1, callback=callback,
            )
            with stream:
                while stream.active:
                    sd.sleep(100)
        except sd.CallbackStop:
            pass
        finally:
            with self._lock:
                self._is_playing = False
                cb = self._on_finished
                self._on_finished = None
            if cb and not self._stop.is_set():
                cb()
            self._dbg("play finished")

    def stop(self) -> None:
        """Request playback stop (thread-safe, non-blocking)."""
        self._stop.set()
        self._dbg("stop requested")
