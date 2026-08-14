"""Environment configuration module: mirror speed testing and pip install.

Provides:
- Mirror latency testing with timeout and retry
- Best mirror selection for Chinese users
- pip install command generation with proper index URLs
- Real-time pip output streaming with progress parsing
"""

import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from logger_config import get_logger

log = get_logger("env_config")

# ---- Mirror sources ----
# NOTE: CUDA torch wheels are NOT on PyPI or its mirrors — they are only on
# download.pytorch.org/whl/cu{ver}. That index is used as --index-url,
# and the PyPI mirror as --extra-index-url for fallback.

PYPI_MIRRORS = {
    "pypi.org":           "https://pypi.org/simple/",
    "Tsinghua (tuna)":    "https://pypi.tuna.tsinghua.edu.cn/simple",
    "Aliyun":             "https://mirrors.aliyun.com/pypi/simple/",
    "USTC":               "https://pypi.mirrors.ustc.edu.cn/simple/",
}

PYTORCH_INDEX_URL = "https://download.pytorch.org/whl/cu{ver}"

# Timeout for mirror speed test (seconds)
MIRROR_TEST_TIMEOUT = 8
# Number of attempts per mirror
MIRROR_TEST_TRIES = 2


# ---- Progress parsing ----

_PROGRESS_RE = re.compile(r'\s*(\d{1,3})%\|')


def parse_pip_progress(line: str) -> str | None:
    """Extract a progress summary from a pip output line.

    Returns a human-readable string like "Download progress: 45%" or None.
    """
    line_stripped = line.strip()
    if not line_stripped:
        return None

    m = _PROGRESS_RE.match(line_stripped)
    if m:
        pct = m.group(1)
        return f"Download progress: {pct}%"

    # Detect "Downloading ..." header line
    dl_match = re.search(
        r'Downloading\s+(?:https?://\S*?/)?([\w\-.%+]+?\.whl)\s*\(?([\d.]+)\s*(\w+)\)?',
        line_stripped
    )
    if dl_match:
        fname = dl_match.group(1)
        size_val = dl_match.group(2)
        size_unit = dl_match.group(3)
        short = fname[:50] + "..." if len(fname) > 50 else fname
        return f"Downloading {short} ({size_val} {size_unit})"

    return None


# ---- Mirror speed testing ----

def _test_single_mirror(url: str, timeout: float = MIRROR_TEST_TIMEOUT) -> float | None:
    """Time a HEAD request to a mirror URL. Returns latency in ms, or None if unreachable."""
    for attempt in range(MIRROR_TEST_TRIES):
        try:
            req = urllib.request.Request(url, method="HEAD")
            start = time.perf_counter()
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                _ = resp.read(1)
            elapsed = (time.perf_counter() - start) * 1000
            return elapsed
        except Exception:
            if attempt < MIRROR_TEST_TRIES - 1:
                time.sleep(0.5)
    return None


def test_all_mirrors(
    mirrors: dict[str, str],
    cuda_ver: str | None = None,
    callback=None,
) -> list[tuple[str, str, float]]:
    """Test all mirrors and return sorted results: [(name, url, latency_ms), ...].

    Each entry in `mirrors` maps name → url_template. If `cuda_ver` is given,
    `{ver}` in the template is replaced.
    """
    results = []
    for name, url_tpl in mirrors.items():
        url = url_tpl.format(ver=cuda_ver) if cuda_ver and "{ver}" in url_tpl else url_tpl
        if callback:
            callback(f"Testing {name}: {url[:60]}...")
        latency = _test_single_mirror(url)
        if latency is not None:
            results.append((name, url, latency))
            if callback:
                callback(f"  {name}: {latency:.0f} ms OK")
        else:
            if callback:
                callback(f"  {name}: unreachable, skipped")
    results.sort(key=lambda x: x[2])
    return results


def find_best_mirrors(
    cuda_ver: str, callback=None
) -> tuple[str, str, str]:
    """Find the fastest PyPI mirror and return the PyTorch CUDA index URL.

    Returns (pypi_name, pypi_url, pytorch_index_url).
    Falls back to pypi.org if all mirrors fail.
    """
    cuda_ver_no_dot = cuda_ver.replace(".", "")
    pytorch_index_url = PYTORCH_INDEX_URL.format(ver=cuda_ver_no_dot)

    if callback:
        callback("")
        callback("=== Testing PyPI mirrors (for fallback) ===")

    results = test_all_mirrors(PYPI_MIRRORS, callback=callback)

    if callback:
        callback("")
        callback(f"=== Testing PyTorch CUDA index (cu{cuda_ver_no_dot}) ===")
        callback(f"URL: {pytorch_index_url}")

    pt_latency = _test_single_mirror(pytorch_index_url)
    if callback:
        if pt_latency is not None:
            callback(f"  pytorch.org CUDA index: {pt_latency:.0f} ms OK")
        else:
            callback("  pytorch.org CUDA index: UNREACHABLE")

    if callback:
        callback("")
        callback("=== Mirror Speed Results ===")

    default = ("pypi.org", "https://pypi.org/simple/")
    if results:
        for name, url, lat in results:
            marker = " <-- SELECTED" if name == results[0][0] else ""
            if callback:
                callback(f"  PyPI      {name:20s}  {lat:7.0f} ms{marker}")
        best = (results[0][0], results[0][1])
    else:
        if callback:
            callback("  All PyPI mirrors unreachable, using pypi.org")
        best = default

    if pt_latency is not None and callback:
        callback(f"  PyTorch   {'pytorch.org':20s}  {pt_latency:7.0f} ms (primary index)")

    return best[0], best[1], pytorch_index_url


# ---- Installation command generation ----

def get_torchvision_version(torch_version: str) -> str:
    """Map a torch version to its matching torchvision version.

    torchvision uses an independent 0.x scheme where torch 2.6 -> 0.21,
    torch 2.7 -> 0.22, etc. (torchvision minor = torch minor + 15).
    """
    try:
        major, minor = torch_version.split(".")[:2]
        return f"0.{int(minor) + 15}.0"
    except (ValueError, TypeError):
        return "0.21.0"


def get_install_command(
    python_exe: str,
    torch_version: str,
    cuda_suffix: str,
    pypi_mirror_url: str,
    force_reinstall: bool = False,
) -> str:
    """Generate a complete pip install command for CUDA PyTorch.

    Key design:
    - --index-url points to pytorch.org (CUDA wheel primary index)
    - --extra-index-url points to fastest domestic mirror (fallback for deps)
    - --force-reinstall replaces existing CPU torch build

    Args:
        python_exe: Path to Python executable
        torch_version: e.g. "2.6.0"
        cuda_suffix: e.g. "126"
        pypi_mirror_url: e.g. "https://mirrors.aliyun.com/pypi/simple/"
        force_reinstall: Whether to add --force-reinstall

    Returns:
        Full pip command string
    """
    pytorch_url = PYTORCH_INDEX_URL.format(ver=cuda_suffix)
    pypi_host = pypi_mirror_url.split("//")[1].split("/")[0]

    parts = [
        f'"{python_exe}"',
        "-m", "pip", "install",
        "--index-url", pytorch_url,
        "--extra-index-url", pypi_mirror_url,
        "--trusted-host", "download.pytorch.org",
        "--trusted-host", pypi_host,
    ]
    if force_reinstall:
        parts.append("--force-reinstall")
    parts.append(f"torch=={torch_version}")
    parts.append(f"torchaudio=={torch_version}")
    parts.append(f"torchvision=={get_torchvision_version(torch_version)}")
    return " ".join(parts)


def get_chatterbox_install_command(
    python_exe: str,
    project_dir: str,
    pypi_mirror_url: str | None = None,
    cuda_suffix: str | None = None,
) -> str:
    """Generate a ``pip install -e .[mic]`` command for the chatterbox package.

    The CUDA torch/torchaudio wheels are installed first by the auto-config
    flow, so this command only needs the fastest PyPI mirror to pull the
    remaining pure-Python dependencies (transformers, librosa, etc.). The
    ``[mic]`` extra installs the optional microphone-output backends
    (voicemeeter-api / pycaw / sounddevice) so the whole app is usable after a
    single auto-configure run.

    ``cuda_suffix`` (e.g. "126") adds the pytorch.org CUDA index as an
    extra index so that, if torch ever needs reinstalling here, pip still
    prefers the matching CUDA wheel instead of the CPU wheel from PyPI.
    """
    parts = [
        f'"{python_exe}"',
        "-m", "pip", "install",
        "-e", f'"{project_dir}[mic]"',
    ]
    if pypi_mirror_url:
        parts.extend(["--index-url", pypi_mirror_url])
    if cuda_suffix:
        pytorch_index_url = PYTORCH_INDEX_URL.format(ver=cuda_suffix)
        parts.extend(["--extra-index-url", pytorch_index_url])
        parts.extend(["--trusted-host", "download.pytorch.org"])
    return " ".join(parts)


# ---- pip install execution ----

def run_pip_install(
    command: str,
    on_output=None,
    on_complete=None,
) -> threading.Thread:
    """Execute pip install in a background thread with real-time output.

    Args:
        command: Full pip command string
        on_output: callable(str) — called for each output line
        on_complete: callable(int, float) — called with (exit_code, elapsed_sec)

    Returns:
        The background reader thread (so caller can check is_alive())

    Note: This function starts a daemon thread and returns immediately.
    """

    def _stream_reader():
        """Read stdout/stderr from the pip subprocess in a background thread."""
        t_start = time.perf_counter()
        try:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                shell=True,
                bufsize=1,
            )
            for line in process.stdout:
                stripped = line.rstrip("\n\r")
                if on_output:
                    on_output(stripped)
            process.wait()
            elapsed = time.perf_counter() - t_start
            if on_complete:
                on_complete(process.returncode, elapsed)
        except Exception as e:
            elapsed = time.perf_counter() - t_start
            if on_output:
                on_output(f"[ERROR] {e}")
            if on_complete:
                on_complete(-1, elapsed)

    thread = threading.Thread(target=_stream_reader, daemon=True)
    thread.start()
    # Return the thread so the caller can check if it's alive
    return thread


# Debug entry point
if __name__ == "__main__":
    print("=== Mirror Speed Test ===\n")

    def _log(msg):
        print(f"  {msg}")

    from app_utils import get_required_torch_version
    from hw_detect import detect_hardware, resolve_pytorch_cuda_suffix

    info = detect_hardware()
    cuda_driver = info.get("cuda_driver_ver", "N/A")
    torch_ver = get_required_torch_version()
    if cuda_driver not in ("N/A", "Unknown"):
        suffix = resolve_pytorch_cuda_suffix(cuda_driver, torch_ver)
        print(f"Detected CUDA driver {cuda_driver} -> suffix {suffix}\n")
    else:
        suffix = "126"
        print(f"No GPU detected, using default suffix {suffix}\n")

    name, url, pt_url = find_best_mirrors(suffix, callback=_log)
    print(f"\nBest PyPI mirror: {name} → {url}")
    print(f"PyTorch CUDA index: {pt_url}")

    # Generate sample command
    cmd = get_install_command(
        python_exe=sys.executable,
        torch_version="2.6.0",
        cuda_suffix="126",
        pypi_mirror_url=url,
        force_reinstall=False,
    )
    print(f"\nSample install command:\n  {cmd}")
