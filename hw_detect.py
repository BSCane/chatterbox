"""Hardware detection module for GPU, CUDA, and PyTorch status.

Uses nvidia-smi (subprocess) for GPU info and torch APIs if available.
Safe to call even when torch is not installed — all torch imports are lazy.
"""

import re
import subprocess
import sys
import time
from pathlib import Path

from app_utils import (
    get_chatterbox_version,
    get_dependency_status,
    get_torch_version,
    is_torch_installed,
)
from logger_config import get_logger

log = get_logger("hw_detect")

# ---- CUDA version mapping ----

# PyTorch CUDA versions in descending order → minimum driver required
_PT_CUDA_VERSIONS = [
    ("128", 12.8),
    ("126", 12.6),
    ("124", 12.4),
    ("121", 12.1),
    ("118", 11.8),
]

# Known minimum torch versions for each CUDA suffix
_CUDA_MIN_TORCH = {
    "128": (2, 7),  # cu128 starts at torch 2.7.0
}


def detect_hardware() -> dict:
    """Detect GPU model, CUDA status, PyTorch build info.

    Uses nvidia-smi (subprocess) for GPU info and torch APIs if available.
    Safe to call even when torch is not installed.

    Returns a dict with keys: gpu_name, driver_ver, gpu_memory,
    cuda_driver_ver, torch_installed, torch_ver, torch_cuda_available,
    torch_cuda_ver, chatterbox_ver, python_exe, python_ver.
    """
    info: dict = {}

    # 1. GPU info via nvidia-smi (no torch needed)
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode == 0 and result.stdout.strip():
            parts = [p.strip() for p in result.stdout.strip().split(",")]
            info["gpu_name"] = parts[0] if len(parts) > 0 else "Unknown"
            info["driver_ver"] = parts[1] if len(parts) > 1 else "Unknown"
            info["gpu_memory"] = f"{parts[2]} MiB" if len(parts) > 2 else "Unknown"

            r2 = subprocess.run(
                ["nvidia-smi"], capture_output=True, text=True, timeout=10
            )
            cuda_match = re.search(r"CUDA Version:\s*([\d.]+)", r2.stdout)
            info["cuda_driver_ver"] = cuda_match.group(1) if cuda_match else "Unknown"
            log.debug("nvidia-smi: gpu=%s driver=%s cuda=%s",
                     info["gpu_name"], info["driver_ver"], info["cuda_driver_ver"])
        else:
            log.debug("nvidia-smi returned empty — no GPU detected")
            info["gpu_name"] = "N/A"
            info["driver_ver"] = "N/A"
            info["gpu_memory"] = "N/A"
            info["cuda_driver_ver"] = "N/A"
    except FileNotFoundError:
        log.debug("nvidia-smi not found in PATH")
        info["gpu_name"] = "nvidia-smi not found"
        info["driver_ver"] = "N/A"
        info["gpu_memory"] = "N/A"
        info["cuda_driver_ver"] = "N/A"
    except Exception as e:
        log.warning("nvidia-smi failed: %s", e)
        info["driver_ver"] = "N/A"
        info["gpu_memory"] = "N/A"
        info["cuda_driver_ver"] = "N/A"

    # 2. PyTorch info (lazy import, safe when torch missing)
    torch_ok = False
    try:
        import torch
        torch_ok = True
        info["torch_ver"] = torch.__version__
        info["torch_cuda_available"] = torch.cuda.is_available()
        info["torch_cuda_ver"] = (
            torch.version.cuda if torch.cuda.is_available() else "N/A"
        )
        info["torch_cudnn_ver"] = (
            str(torch.backends.cudnn.version())
            if torch.cuda.is_available() else "N/A"
        )
        if torch.cuda.is_available():
            info["gpu_count"] = torch.cuda.device_count()
            gpu_names = [torch.cuda.get_device_name(i) for i in range(info["gpu_count"])]
            info["torch_gpu_names"] = ", ".join(gpu_names)
    except ImportError:
        log.debug("torch not installed")
        info["torch_ver"] = "NOT INSTALLED"
        info["torch_cuda_available"] = False
        info["torch_cuda_ver"] = "N/A"
        info["torch_cudnn_ver"] = "N/A"

    # 3. chatterbox info
    info["chatterbox_ver"] = get_chatterbox_version() or "NOT INSTALLED"

    # 4. Python environment
    info["python_exe"] = sys.executable
    info["python_ver"] = sys.version.split()[0]
    info["torch_installed"] = torch_ok

    return info


def format_detection_report(info: dict) -> str:
    """Format hardware detection dict into a readable multi-line report."""
    lines = [
        "=" * 50,
        "Hardware & Environment Detection Report",
        "=" * 50,
        "",
        "[GPU / Driver]",
        f"  GPU Model            : {info.get('gpu_name', 'N/A')}",
        f"  NVIDIA Driver        : {info.get('driver_ver', 'N/A')}",
        f"  GPU Memory           : {info.get('gpu_memory', 'N/A')}",
        f"  CUDA Driver Version  : {info.get('cuda_driver_ver', 'N/A')}",
        "",
        "[Python Environment]",
        f"  Python Version       : {info.get('python_ver', 'N/A')}",
        f"  Python Executable    : {info.get('python_exe', 'N/A')}",
        f"  PyTorch              : {info.get('torch_ver', 'N/A')}",
        f"  CUDA Available       : {info.get('torch_cuda_available', False)}",
        f"  CUDA Version         : {info.get('torch_cuda_ver', 'N/A')}",
        f"  cuDNN Version        : {info.get('torch_cudnn_ver', 'N/A')}",
        f"  chatterbox           : {info.get('chatterbox_ver', 'N/A')}",
    ]
    return "\n".join(lines)


def resolve_pytorch_cuda_suffix(driver_cuda_ver: str, torch_ver: str) -> str:
    """Map the NVIDIA driver CUDA version to the best PyTorch wheel suffix.

    A CUDA 12.8 driver can run PyTorch wheels built for 12.6 or 12.4
    (backward compatible), but the reverse is not true. This function
    picks the HIGHEST PyTorch CUDA version that:
      - is <= the driver version, AND
      - actually has a wheel for the required torch version.

    Args:
        driver_cuda_ver: e.g. "12.8" from nvidia-smi
        torch_ver: e.g. "2.6.0" from chatterbox requirements

    Returns:
        CUDA suffix string, e.g. "126"
    """
    try:
        parts = driver_cuda_ver.split(".")
        major = int(parts[0])
        minor = int(parts[1]) if len(parts) > 1 else 0
        driver = float(f"{major}.{minor}")
    except (ValueError, IndexError):
        log.debug("resolve_cuda_suffix: invalid driver ver=%s, fallback to 124", driver_cuda_ver)
        return "124"  # safe fallback

    tv = tuple(int(x) for x in torch_ver.split(".")[:3])

    for suffix, min_driver in _PT_CUDA_VERSIONS:
        if driver >= min_driver:
            # Check known-bad: does this CUDA suffix have our torch version?
            min_tv = _CUDA_MIN_TORCH.get(suffix)
            if min_tv is None or tv >= min_tv:
                log.debug("resolve_cuda_suffix: driver=%s torch=%s → cu%s",
                         driver_cuda_ver, torch_ver, suffix)
                return suffix
            log.debug("resolve_cuda_suffix: cu%s requires torch>=%s, have %s — skipping",
                     suffix, ".".join(map(str, min_tv)), torch_ver)
            continue

    log.warning("resolve_cuda_suffix: no matching CUDA version for driver=%s, fallback to 124",
                driver_cuda_ver)


def get_display_device() -> str:
    """Return a short string describing the current compute device."""
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            mem = torch.cuda.get_device_properties(0).total_mem // (1024 ** 2)
            return f"cuda ({name}, {mem} MiB)"
        return "cpu"
    except ImportError:
        return "cpu (torch not installed)"


# Debug entry point
if __name__ == "__main__":
    t0 = time.perf_counter()
    hw = detect_hardware()
    elapsed = time.perf_counter() - t0
    print(format_detection_report(hw))
    print(f"\nDetection took {elapsed:.2f}s")

    if hw.get("torch_installed"):
        from app_utils import get_required_torch_version
        tv = get_required_torch_version()
        cuda = hw.get("cuda_driver_ver", "N/A")
        if cuda != "N/A" and cuda != "Unknown":
            suffix = resolve_pytorch_cuda_suffix(cuda, tv)
            print(f"\nResolved PyTorch CUDA suffix: cu{suffix} (driver={cuda}, torch={tv})")
