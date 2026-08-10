"""Utility functions with lazy dependency checking.

All ML imports are done lazily so the GUI can start even when torch or
chatterbox are not installed. The GUI then offers toolbar buttons to detect
and configure the environment.
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def is_torch_installed() -> bool:
    """Return True if torch is importable (does not trigger full init)."""
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def is_torch_cuda_available() -> bool:
    """Return True if torch is installed AND CUDA is available."""
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def get_torch_version() -> str | None:
    """Return torch version string, or None if not installed."""
    try:
        import torch
        return torch.__version__
    except ImportError:
        return None


def is_chatterbox_installed() -> bool:
    """Return True if chatterbox package metadata exists.

    Uses importlib.metadata to avoid triggering the heavy model imports
    in chatterbox/__init__.py. Does NOT import torch or chatterbox models.
    """
    try:
        from importlib.metadata import version
        version("chatterbox-tts")
        return True
    except Exception:
        return False


def get_chatterbox_version() -> str | None:
    """Return chatterbox version, or None if not installed.

    Uses importlib.metadata to avoid triggering heavy imports.
    """
    try:
        from importlib.metadata import version
        return version("chatterbox-tts")
    except Exception:
        return None


def get_dependency_status() -> dict:
    """Return a dict summarizing which ML dependencies are available."""
    return {
        "torch_installed": is_torch_installed(),
        "torch_cuda_avail": is_torch_cuda_available(),
        "torch_ver": get_torch_version(),
        "chatterbox_installed": is_chatterbox_installed(),
        "chatterbox_ver": get_chatterbox_version(),
        "python_exe": sys.executable,
        "python_ver": sys.version.split()[0],
    }


def get_required_torch_version() -> str:
    """Extract the required torch version from installed chatterbox metadata.

    Falls back to '2.6.0' if metadata is unavailable.
    """
    try:
        from importlib.metadata import requires
        reqs = requires("chatterbox-tts") or []
        for req in reqs:
            import re
            m = re.search(r'torch\s*==\s*([\d.]+)', req)
            if m:
                return m.group(1)
    except Exception:
        pass
    return "2.6.0"  # safe fallback


def decide_device(
    torch_cuda_available: bool,
    user_preference: str | None = None
) -> str:
    """Decide which device to use for inference.

    Priority: user preference > CUDA availability > CPU fallback.
    Returns 'cuda' or 'cpu'.
    """
    if user_preference == "cuda" and torch_cuda_available:
        return "cuda"
    if user_preference == "cpu":
        return "cpu"
    return "cuda" if torch_cuda_available else "cpu"


def get_python_command() -> str:
    """Return the Python exe path suitable for subprocess calls."""
    return sys.executable
