"""Portable environment setup: keep all downloads/caches inside the project.

This module redirects every download or cache location used by the app
(HuggingFace model weights, pkuseg segmentation model, torch hub cache and
pip download cache) into subdirectories of the project itself. The goal is a
self-contained installation that does not depend on conda and does not write
into the user's home directory or system Python.

Debug interface:
    Set the environment variable KEY2VOICE_DEBUG=1 (or true/yes/on) to enable
    verbose logging of where each cache directory points. The module also has a
    ``python -m portable_env`` entry point that prints the resolved redirects.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

# All cache/download directories live under the project so the app is
# self-contained and easy to move or delete.
CACHE_DIR = PROJECT_DIR / ".cache"
HF_HOME_DIR = CACHE_DIR / "huggingface"
TORCH_HOME_DIR = CACHE_DIR / "torch"
PIP_CACHE_DIR = CACHE_DIR / "pip"
PKUSEG_HOME_DIR = PROJECT_DIR / ".pkuseg"

# Environment variables used by the libraries we redirect.
ENV_REDIRECTS: dict[str, str] = {
    "HF_HOME": str(HF_HOME_DIR),
    "TORCH_HOME": str(TORCH_HOME_DIR),
    "PIP_CACHE_DIR": str(PIP_CACHE_DIR),
    "PKUSEG_HOME": str(PKUSEG_HOME_DIR),
}

DEBUG_ENV_VAR = "KEY2VOICE_DEBUG"


def is_debug_enabled() -> bool:
    """Return True when KEY2VOICE_DEBUG is set to a truthy value."""
    return os.environ.get(DEBUG_ENV_VAR, "").strip().lower() in {
        "1", "true", "yes", "on",
    }


def setup_portable_env() -> dict[str, str]:
    """Redirect cache/download env vars into the project directory.

    Uses ``os.environ.setdefault`` so an externally provided value still wins,
    which is useful when a user wants to override a specific cache location.

    Returns a mapping of env var name -> final resolved value.
    """
    for key, value in ENV_REDIRECTS.items():
        os.environ.setdefault(key, value)

    if is_debug_enabled():
        for key, value in ENV_REDIRECTS.items():
            print(f"[portable_env] {key}={os.environ[key]}")

    return {key: os.environ[key] for key in ENV_REDIRECTS}


def ensure_portable_dirs() -> list[str]:
    """Create the redirect target directories and return their paths."""
    dirs = [HF_HOME_DIR, TORCH_HOME_DIR, PIP_CACHE_DIR, PKUSEG_HOME_DIR]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
        if is_debug_enabled():
            print(f"[portable_env] ensured dir: {d}")
    return [str(d) for d in dirs]


def get_portable_report() -> str:
    """Return a human-readable summary of the portable layout (for debug)."""
    lines = [
        "Portable environment layout:",
        f"  project       = {PROJECT_DIR}",
        f"  HF_HOME       = {os.environ.get('HF_HOME')}",
        f"  TORCH_HOME    = {os.environ.get('TORCH_HOME')}",
        f"  PIP_CACHE_DIR = {os.environ.get('PIP_CACHE_DIR')}",
        f"  PKUSEG_HOME   = {os.environ.get('PKUSEG_HOME')}",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    # Debug entry point: print the resolved redirects.
    os.environ[DEBUG_ENV_VAR] = "1"
    setup_portable_env()
    ensure_portable_dirs()
    print(get_portable_report())
