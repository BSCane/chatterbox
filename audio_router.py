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
import re
import subprocess
import time
from pathlib import Path
from typing import Callable, Optional

from logger_config import get_logger

log = get_logger("audio_router")

# VoiceMeeter editions, tried in order until one connects and reports a
# matching ``type``. The correct edition matters because the virtual input
# (VAIO) and virtual output (B1) strip/bus indices differ per edition.
VM_KINDS = ("basic", "banana", "potato")

# Common install roots used to locate the VoiceMeeter executable.
_VM_INSTALL_ROOTS = (
    r"C:\Program Files (x86)\VB",
    r"C:\Program Files\VB",
)

# Delay after auto-starting VoiceMeeter before retrying the connection.
START_WAIT_SECONDS = 2.0


# --------------------------------------------------------------------------- #
# Pure device-name scoring (no audio backend required)
# --------------------------------------------------------------------------- #

def _has_hardware_bus(name_lower: str) -> bool:
    """True if the device name mirrors a hardware output bus (A1..A5)."""
    for i in range(1, 6):
        if f"out a{i}" in name_lower:
            return True
    return bool(re.search(r"out [1-5](?:\s|$|\))", name_lower))


def score_vaio_playback(name: str) -> int:
    """Score a render device name for being the VoiceMeeter VAIO input.

    Returns -1 for devices that are definitely not the primary VAIO input.
    """
    n = name.lower()
    if "voicemeeter" not in n:
        return -1
    if "aux" in n or "vaio3" in n:
        return -1
    if "input" not in n:
        return -1
    return 100


def score_b1_recording(name: str) -> int:
    """Score a capture device name for being the VoiceMeeter Out B1 mic.

    Returns -1 for devices that are definitely not the B1 virtual microphone.
    """
    n = name.lower()
    if "voicemeeter" not in n:
        return -1
    if "aux" in n or "vaio3" in n:
        return -1
    if "b1" in n:
        return 100
    # Explicit other virtual buses (B2..B5) are not the B1 microphone.
    if re.search(r"\bb[2-5]\b", n):
        return -1
    # Legacy bare "VoiceMeeter Output" naming; skip hardware bus mirrors.
    if "out" in n and not _has_hardware_bus(n):
        return 10
    return -1


def match_vaio_playback_name(name: str) -> bool:
    """Return True if a render device name is the VoiceMeeter VAIO input."""
    return score_vaio_playback(name) > 0


def match_b1_recording_name(name: str) -> bool:
    """Return True if a capture device name is VoiceMeeter Out B1."""
    return score_b1_recording(name) > 0


# --------------------------------------------------------------------------- #
# VoiceMeeter install / process detection
# --------------------------------------------------------------------------- #

def find_voicemeeter_exe() -> Optional[str]:
    """Return an installed VoiceMeeter executable path, or None."""
    for root in _VM_INSTALL_ROOTS:
        base = Path(root)
        if not base.is_dir():
            continue
        try:
            for sub in base.iterdir():
                if not sub.is_dir():
                    continue
                for exe in sub.iterdir():
                    name = exe.name.lower()
                    if exe.is_file() and name.startswith("voicemeeter") and name.endswith(".exe"):
                        return str(exe)
        except OSError:
            continue
    return None


def is_voicemeeter_running(runner: Optional[Callable] = None) -> bool:
    """Return True if a VoiceMeeter process appears in ``tasklist`` output."""
    runner = runner or subprocess.run
    try:
        out = runner(
            ["tasklist", "/FO", "CSV", "/NH"],
            capture_output=True, text=True, timeout=5,
        ).stdout.lower()
    except Exception:
        return False
    return "voicemeeter" in out


def start_voicemeeter(
    exe_path: Optional[str] = None,
    popen: Optional[Callable] = None,
) -> bool:
    """Launch VoiceMeeter. Returns False when no executable is available."""
    popen = popen or subprocess.Popen
    path = exe_path or find_voicemeeter_exe()
    if not path:
        return False
    try:
        popen([path])
        return True
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# Snapshot
# --------------------------------------------------------------------------- #

@dataclass
class RoutingSnapshot:
    """State saved before enabling routing; restored on disable."""

    vm_strip0_b1: bool = False      # physical mic -> B1
    vm_vaio_b1: bool = False        # VAIO -> B1
    vm_vaio_a1: bool = False        # VAIO -> A1
    vm_bus_b1_mute: bool = False    # B1 bus mute
    windows_rec_id: str = ""

    def to_json(self) -> str:
        return json.dumps({
            "vm_strip0_b1": self.vm_strip0_b1,
            "vm_vaio_b1": self.vm_vaio_b1,
            "vm_vaio_a1": self.vm_vaio_a1,
            "vm_bus_b1_mute": self.vm_bus_b1_mute,
            "windows_rec_id": self.windows_rec_id,
        })

    @classmethod
    def from_json(cls, s: str) -> "RoutingSnapshot":
        data = json.loads(s)
        return cls(
            vm_strip0_b1=data.get("vm_strip0_b1", False),
            vm_vaio_b1=data.get("vm_vaio_b1", False),
            vm_vaio_a1=data.get("vm_vaio_a1", False),
            vm_bus_b1_mute=data.get("vm_bus_b1_mute", False),
            windows_rec_id=data.get("windows_rec_id", ""),
        )


class AudioRouterError(Exception):
    """Raised on VoiceMeeter routing / device switching failures."""


class AudioRouter:
    """Manage VoiceMeeter routing + Windows default recording device."""

    def __init__(
        self,
        debug: bool = False,
        on_debug: Optional[Callable[[str], None]] = None,
        snapshot_path: Optional[Path] = None,
    ):
        self.debug = debug
        self.on_debug = on_debug
        self._vm = None
        self._kind: Optional[str] = None
        self._vaio_strip = 2   # basic default; recomputed after connect()
        self._b1_bus = 1       # basic default; recomputed after connect()
        self._snapshot_path = snapshot_path or (Path(__file__).parent / "mic_routing_snapshot.json")

    def _dbg(self, msg: str) -> None:
        """Emit a debug line to both the logger and the optional callback."""
        if self.debug:
            log.debug(msg)
        if self.on_debug is not None:
            self.on_debug(msg)

    # -- lifecycle ---------------------------------------------------

    @staticmethod
    def _import_voicemeeterlib():
        try:
            import voicemeeterlib  # lazy import
            return voicemeeterlib
        except Exception as e:
            log.debug("voicemeeterlib unavailable: %s", e)
            return None

    @staticmethod
    def _logout_quiet(vm) -> None:
        try:
            vm.logout()
        except Exception:
            pass

    def _connect_kind(self, voicemeeterlib, kind: str):
        """Build + login a remote of ``kind``. Returns (vm, kind) or (None, None)."""
        try:
            vm = voicemeeterlib.api(kind)
        except Exception as e:
            # CAPIError here is non-fatal in some editions (e.g. a version
            # probe returning -2); log and try the next kind.
            self._dbg(f"api({kind}) failed: {e}")
            return None, None
        if vm is None:
            return None, None
        try:
            vm.login()
        except Exception as e:
            self._dbg(f"login({kind}) failed: {e}")
            self._logout_quiet(vm)
            return None, None
        # Confirm the actual running edition matches the kind we built, so the
        # strip/bus layout is correct (e.g. a Banana install has VAIO at strip
        # 3, not 2). A running VoiceMeeter accepts any login but reports its
        # true type via ``vm.type``.
        try:
            actual = vm.type
        except Exception:
            actual = None
        if actual and actual != kind:
            self._dbg(f"edition mismatch: tried {kind}, actual {actual}")
            self._logout_quiet(vm)
            return None, None
        return vm, kind

    def _connect_any(self, voicemeeterlib):
        for kind in VM_KINDS:
            vm, kind = self._connect_kind(voicemeeterlib, kind)
            if vm is not None:
                return vm, kind
        return None, None

    def connect(self, auto_start: bool = False) -> bool:
        """Connect to the VoiceMeeter engine, auto-detecting its edition.

        When ``auto_start`` is True and no running engine is found, try to
        launch the installed VoiceMeeter executable and retry once.
        """
        voicemeeterlib = self._import_voicemeeterlib()
        if voicemeeterlib is None:
            self._dbg("connect failed: voicemeeterlib unavailable")
            return False

        vm, kind = self._connect_any(voicemeeterlib)
        if vm is None and auto_start and start_voicemeeter():
            self._dbg("auto-starting VoiceMeeter")
            time.sleep(START_WAIT_SECONDS)
            vm, kind = self._connect_any(voicemeeterlib)

        if vm is None:
            self._vm = None
            self._dbg("connect failed: VoiceMeeter not running or not installed")
            return False

        self._vm = vm
        self._kind = kind
        self._vaio_strip = vm.kind.phys_in
        self._b1_bus = vm.kind.phys_out
        self._dbg(
            f"connected to VoiceMeeter ({kind}), "
            f"VAIO=strip[{self._vaio_strip}], B1=bus[{self._b1_bus}]"
        )
        return True

    def disconnect(self) -> None:
        if self._vm is not None:
            self._logout_quiet(self._vm)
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
        best, best_score = None, -1
        try:
            from pycaw.pycaw import EDataFlow  # lazy import
            for dev in self._all_devices(EDataFlow.eRender):
                score = score_vaio_playback(dev.FriendlyName)
                if score > best_score:
                    best, best_score = dev, score
        except Exception as e:
            self._dbg(f"find_vaio_playback failed: {e}")
        return best

    def find_b1_recording(self):
        best, best_score = None, -1
        try:
            from pycaw.pycaw import EDataFlow  # lazy import
            for dev in self._all_devices(EDataFlow.eCapture):
                score = score_b1_recording(dev.FriendlyName)
                if score > best_score:
                    best, best_score = dev, score
        except Exception as e:
            self._dbg(f"find_b1_recording failed: {e}")
        return best

    # -- snapshot ----------------------------------------------------

    def capture(self) -> RoutingSnapshot:
        snap = RoutingSnapshot()
        if self._vm is not None:
            try:
                snap.vm_strip0_b1 = bool(self._vm.strip[0].B1)
                snap.vm_vaio_b1 = bool(self._vm.strip[self._vaio_strip].B1)
                snap.vm_vaio_a1 = bool(self._vm.strip[self._vaio_strip].A1)
                snap.vm_bus_b1_mute = bool(self._vm.bus[self._b1_bus].mute)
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
                "strip-0": {"B1": True},                                  # keep physical mic
                f"strip-{self._vaio_strip}": {"A1": True, "B1": True},    # VAIO -> B1 + A1
                f"bus-{self._b1_bus}": {"mute": False},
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
                    "strip-0": {"B1": snap.vm_strip0_b1},
                    f"strip-{self._vaio_strip}": {
                        "B1": snap.vm_vaio_b1,
                        "A1": snap.vm_vaio_a1,
                    },
                    f"bus-{self._b1_bus}": {"mute": snap.vm_bus_b1_mute},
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