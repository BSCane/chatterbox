"""One-click device-optimized environment setup (backend of setup.bat).

This module replaces the GUI's old "Auto Configure" button. It performs the
full download/install flow so that, when the user launches the GUI, all
dependencies and model weights are already in place for their specific device:

1. Redirect every cache/download into the project directory (portable layout)
2. Detect GPU/CUDA and resolve the best PyTorch CUDA wheel suffix
3. Test mirrors and install PyTorch (CUDA on GPU, CPU otherwise)
4. Install the chatterbox package together with its [mic] extras
5. Pre-download the model weights so the GUI is ready to synthesize

Debug interface:
    KEY2VOICE_DEBUG=1          -> verbose logging of resolved paths/commands
    python setup_env.py         -> run the setup directly
    python -m setup_env         -> same, as a module
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

# Model files downloaded by ChatterboxMultilingualTTS.from_pretrained with
# t3_model="v3" (the default used by gui_app.py).
MODEL_REPO_ID = "ResembleAI/chatterbox"
MODEL_ALLOW_PATTERNS = [
    "ve.pt",
    "t3_mtl23ls_v3.safetensors",
    "s3gen.pt",
    "grapheme_mtl_merged_expanded_v1.json",
    "conds.pt",
    "Cangjie5_TC.json",
]


def log(msg: str) -> None:
    print(msg, flush=True)


def debug(msg: str) -> None:
    from portable_env import is_debug_enabled
    if is_debug_enabled():
        print(f"[debug] {msg}", flush=True)


def run_command(cmd: str) -> int:
    """Run a shell command with streaming output; return its exit code."""
    log(f"\n$ {cmd}\n")
    return subprocess.call(cmd, shell=True)


def _detect_hardware():
    """Detect GPU/CUDA and resolve the PyTorch wheel suffix (None = no GPU)."""
    from hw_detect import detect_hardware, resolve_pytorch_cuda_suffix
    from app_utils import get_required_torch_version

    info = detect_hardware()
    cuda_driver = info.get("cuda_driver_ver", "N/A")

    torch_ver = get_required_torch_version()
    if sys.version_info >= (3, 14):
        # torch 2.6 has no wheels for Python 3.14+; pyproject pins >=2.9.0 there.
        torch_ver = "2.9.0"

    if cuda_driver in ("N/A", "Unknown"):
        return None, torch_ver, info

    suffix = resolve_pytorch_cuda_suffix(cuda_driver, torch_ver)
    return suffix, torch_ver, info


def _best_pypi_mirror() -> tuple[str, str]:
    """Pick the fastest PyPI mirror (used when there is no GPU)."""
    from env_config import PYPI_MIRRORS, test_all_mirrors

    results = test_all_mirrors(PYPI_MIRRORS)
    if results:
        return results[0][0], results[0][1]
    return "pypi.org", "https://pypi.org/simple/"


def _torch_is_cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def _install_torch(python_exe: str, torch_ver: str, suffix: str,
                   pypi_url: str, force: bool) -> int:
    from env_config import get_install_command

    cmd = get_install_command(
        python_exe=python_exe,
        torch_version=torch_ver,
        cuda_suffix=suffix,
        pypi_mirror_url=pypi_url,
        force_reinstall=force,
    )
    return run_command(cmd)


def _install_chatterbox(python_exe: str, project_dir: Path,
                        pypi_url: str, suffix: str | None) -> int:
    from env_config import get_chatterbox_install_command

    cmd = get_chatterbox_install_command(
        python_exe, str(project_dir), pypi_url, suffix
    )
    return run_command(cmd)


def _predownload_model() -> None:
    from huggingface_hub import snapshot_download

    log(f"  repo   : {MODEL_REPO_ID}")
    log(f"  files  : {len(MODEL_ALLOW_PATTERNS)} files")
    snapshot_download(
        repo_id=MODEL_REPO_ID,
        repo_type="model",
        revision="main",
        allow_patterns=MODEL_ALLOW_PATTERNS,
        token=os.getenv("HF_TOKEN"),
    )


def main() -> int:
    log("=" * 60)
    log("Chatterbox device-optimized setup")
    log("=" * 60)

    from portable_env import setup_portable_env, ensure_portable_dirs

    setup_portable_env()
    ensure_portable_dirs()

    python_exe = sys.executable
    log(f"Python  : {python_exe}")
    log(f"Project : {PROJECT_DIR}")
    debug(f"python version = {sys.version.split()[0]}")

    # 1. Hardware detection
    log("\n[1/5] Detecting hardware ...")
    suffix, torch_ver, info = _detect_hardware()
    log(f"  GPU        : {info.get('gpu_name', 'N/A')}")
    log(f"  CUDA driver: {info.get('cuda_driver_ver', 'N/A')}")
    log(f"  torch ver  : {torch_ver}")
    if suffix:
        log(f"  CUDA suffix: cu{suffix}")
    else:
        log("  CUDA suffix: none (CPU mode)")

    # 2. Mirror testing
    log("\n[2/5] Testing mirrors ...")
    if suffix:
        from env_config import find_best_mirrors
        best_name, best_url, pt_url = find_best_mirrors(suffix, callback=log)
        log(f"\n  Best PyPI mirror: {best_name} ({best_url})")
        log(f"  PyTorch index   : {pt_url}")
    else:
        best_name, best_url = _best_pypi_mirror()
        log(f"  Best PyPI mirror: {best_name} ({best_url})")

    # 3. Install PyTorch (CUDA on GPU, CPU otherwise via chatterbox deps)
    log("\n[3/5] Installing PyTorch ...")
    if suffix:
        force = bool(info.get("torch_installed")) and not _torch_is_cuda()
        rc = _install_torch(python_exe, torch_ver, suffix, best_url, force)
        if rc != 0:
            log("[ERROR] PyTorch CUDA install failed.")
            return rc
        log("  CUDA PyTorch installed.")
    else:
        log("  No NVIDIA GPU — CPU torch will be installed with chatterbox deps.")

    # 4. Install chatterbox + [mic] extras
    log("\n[4/5] Installing chatterbox + [mic] extras ...")
    rc = _install_chatterbox(python_exe, PROJECT_DIR, best_url, suffix)
    if rc != 0:
        log("[ERROR] chatterbox install failed.")
        return rc

    # 5. Pre-download model weights (non-fatal on failure)
    log("\n[5/5] Pre-downloading model weights ...")
    try:
        _predownload_model()
        log("  Model weights ready in project cache.")
    except Exception as e:
        log(f"[WARN] Model pre-download failed ({e}).")
        log("       The GUI will download weights on first synthesis instead.")

    log("\n" + "=" * 60)
    log("[OK] Setup complete. Launch the GUI with run.bat")
    log("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
