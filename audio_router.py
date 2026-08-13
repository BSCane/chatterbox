"""Route TTS audio to a virtual microphone via VoiceMeeter.

Wraps the VoiceMeeter Remote API (internal Strip/Bus routing) and Windows Core
Audio (default recording device switching) behind a single facade with
snapshot/restore support.

The heavy dependencies (``voicemeeterlib``, ``pycaw``) are imported lazily so
this module can be imported and unit-tested without them installed. Device
name matching is factored into pure functions for dependency-free testing.

Debug interface: the class accepts ``debug`` (enable logging) and ``on_debug``
(a callback receiving human-readable debug lines).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable, Optional

from logger_config import get_logger

log = get_logger("audio_router")


@dataclass
class RoutingSnapshot:
    """State saved before enabling routing; restored on disable."""

    vm_strip2_b1: bool = False
    vm_strip2_a1: bool = False
    vm_bus1_mute: bool = False
    windows_rec_id: str = ""

    def to_json(self) -> str:
        return json.dumps({
            "vm_strip2_b1": self.vm_strip2_b1,
            "vm_strip2_a1": self.vm_strip2_a1,
            "vm_bus1_mute": self.vm_bus1_mute,
            "windows_rec_id": self.windows_rec_id,
        })

    @classmethod
    def from_json(cls, s: str) -> "RoutingSnapshot":
        data = json.loads(s)
        return cls(
            vm_strip2_b1=data.get("vm_strip2_b1", False),
            vm_strip2_a1=data.get("vm_strip2_a1", False),
            vm_bus1_mute=data.get("vm_bus1_mute", False),
            windows_rec_id=data.get("windows_rec_id", ""),
        )


def match_vaio_playback_name(name: str) -> bool:
    """Return True if a render device name is the VoiceMeeter VAIO input."""
    n = name.lower()
    return "voicemeeter" in n and "input" in n and "aux" not in n


def match_b1_recording_name(name: str) -> bool:
    """Return True if a capture device name is VoiceMeeter Out B1."""
    n = name.lower()
    return "voicemeeter" in n and "b1" in n and "aux" not in n


class AudioRouterError(Exception):
    """Raised on VoiceMeeter routing / device switching failures."""


class AudioRouter:
    """Manage VoiceMeeter routing + Windows default recording device."""

    VM_KIND = "basic"  # VoiceMeeter Standard

    def __init__(
        self,
        debug: bool = False,
        on_debug: Optional[Callable[[str], None]] = None,
        snapshot_path: Optional[Path] = None,
    ):
        self.debug = debug
        self.on_debug = on_debug
        self._vm = None
        self._snapshot_path = snapshot_path or (Path(__file__).parent / "mic_routing_snapshot.json")

    def _dbg(self, msg: str) -> None:
        """Emit a debug line to both the logger and the optional callback."""
        if self.debug:
            log.debug(msg)
        if self.on_debug is not None:
            self.on_debug(msg)

    # -- lifecycle ---------------------------------------------------

    def connect(self) -> bool:
        """Connect to the VoiceMeeter engine. Return False if not running."""
        try:
            import voicemeeterlib  # lazy import
            self._vm = voicemeeterlib.api(self.VM_KIND)
            self._vm.login()
            self._dbg("connected to VoiceMeeter")
            return True
        except Exception as e:
            self._vm = None
            self._dbg(f"connect failed: {e}")
            return False

    def disconnect(self) -> None:
        if self._vm is not None:
            try:
                self._vm.logout()
            except Exception:
                pass
            self._vm = None
            self._dbg("disconnected from VoiceMeeter")

    def is_connected(self) -> bool:
        return self._vm is not None

    def is_available(self) -> bool:
        return self.find_vaio_playback() is not None and self.find_b1_recording() is not None

    # -- device discovery (pycaw, lazy) ------------------------------

    @staticmethod
    def _all_devices(flow) -> list:
        from pycaw.pycaw import AudioUtilities, DEVICE_STATE  # lazy import
        return AudioUtilities.GetAllDevices(flow.value, DEVICE_STATE.ACTIVE.value)

    def find_vaio_playback(self):
        try:
            from pycaw.pycaw import EDataFlow  # lazy import
            for dev in self._all_devices(EDataFlow.eRender):
                if match_vaio_playback_name(dev.FriendlyName):
                    return dev
        except Exception as e:
            self._dbg(f"find_vaio_playback failed: {e}")
        return None

    def find_b1_recording(self):
        try:
            from pycaw.pycaw import EDataFlow  # lazy import
            for dev in self._all_devices(EDataFlow.eCapture):
                if match_b1_recording_name(dev.FriendlyName):
                    return dev
        except Exception as e:
            self._dbg(f"find_b1_recording failed: {e}")
        return None

    # -- snapshot ----------------------------------------------------

    def capture(self) -> RoutingSnapshot:
        snap = RoutingSnapshot()
        if self._vm is not None:
            try:
                snap.vm_strip2_b1 = bool(self._vm.strip[2].B1)
                snap.vm_strip2_a1 = bool(self._vm.strip[2].A1)
                snap.vm_bus1_mute = bool(self._vm.bus[1].mute)
            except Exception as e:
                self._dbg(f"capture vm state failed: {e}")
        try:
            from pycaw.pycaw import AudioUtilities  # lazy import
            mic = AudioUtilities.GetMicrophone()
            snap.windows_rec_id = mic.id if hasattr(mic, "id") else mic.GetId()
        except Exception as e:
            self._dbg(f"capture windows mic failed: {e}")
        self._dbg(f"captured snapshot: {snap}")
        return snap

    # -- routing -----------------------------------------------------

    def enable_tts_to_mic(self) -> None:
        """Route TTS audio to the virtual microphone and switch default mic."""
        if self._vm is None:
            raise AudioRouterError("VoiceMeeter is not connected")
        try:
            self._vm.apply({
                "strip-0": {"B1": True},           # keep physical mic
                "strip-2": {"A1": True, "B1": True},  # VAIO -> B1 (mic) + A1 (monitor)
                "bus-1": {"mute": False},
            })
        except Exception as e:
            raise AudioRouterError(f"apply routing failed: {e}") from e

        b1 = self.find_b1_recording()
        if b1 is None:
            raise AudioRouterError("VoiceMeeter Out B1 device not found")

        try:
            from pycaw.pycaw import AudioUtilities, ERole  # lazy import
            device_id = b1.id if hasattr(b1, "id") else b1.GetId()
            AudioUtilities.SetDefaultDevice(
                device_id,
                roles=[ERole.eConsole, ERole.eMultimedia, ERole.eCommunications],
            )
        except Exception as e:
            raise AudioRouterError(f"set default recording device failed: {e}") from e
        self._dbg("routing enabled")

    def restore(self, snap: RoutingSnapshot) -> None:
        """Restore VoiceMeeter routing and Windows default recording device."""
        if self._vm is not None:
            try:
                self._vm.apply({
                    "strip-2": {"B1": snap.vm_strip2_b1, "A1": snap.vm_strip2_a1},
                    "bus-1": {"mute": snap.vm_bus1_mute},
                })
            except Exception as e:
                self._dbg(f"restore vm state failed: {e}")
        if snap.windows_rec_id:
            try:
                from pycaw.pycaw import AudioUtilities, ERole  # lazy import
                AudioUtilities.SetDefaultDevice(
                    snap.windows_rec_id,
                    roles=[ERole.eConsole, ERole.eMultimedia, ERole.eCommunications],
                )
            except Exception as e:
                self._dbg(f"restore windows mic failed: {e}")
        self._dbg("routing restored")

    # -- persistence -------------------------------------------------

    def save_snapshot(self, snap: RoutingSnapshot) -> None:
        self._snapshot_path.write_text(snap.to_json(), encoding="utf-8")
        self._dbg(f"saved snapshot to {self._snapshot_path}")

    def load_snapshot(self) -> Optional[RoutingSnapshot]:
        try:
            if not self._snapshot_path.exists():
                return None
            return RoutingSnapshot.from_json(self._snapshot_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, KeyError, TypeError, OSError):
            return None

    def clear_snapshot(self) -> None:
        try:
            self._snapshot_path.unlink(missing_ok=True)
        except Exception:
            pass
