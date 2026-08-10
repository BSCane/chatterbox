"""Unit test suite for Chatterbox TTS GUI application.

Covers all core functions: hardware detection, CUDA resolution, mirror testing,
install command generation, dependency status, progress parsing, and GUI widget
integrity.

Usage:
    python debug_tests.py
"""

import os
import sys
import time
import tkinter as tk
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

# ---- Import modules under test ----
from app_utils import (
    decide_device,
    get_dependency_status,
    get_python_command,
    get_required_torch_version,
    is_chatterbox_installed,
    is_torch_cuda_available,
    is_torch_installed,
)
from env_config import (
    PYPI_MIRRORS,
    find_best_mirrors,
    get_install_command,
    parse_pip_progress,
    test_all_mirrors,
)
from hw_detect import (
    detect_hardware,
    format_detection_report,
    resolve_pytorch_cuda_suffix,
)

# ---- Test Framework ----

PASS = 0
FAIL = 1

total = 0
passed = 0

def test(name: str) -> None:
    global total
    total += 1
    print(f"\n  {total:02d}. {name}")

def ok(msg: str = "") -> None:
    global passed
    passed += 1
    suffix = f" — {msg}" if msg else ""
    print(f"    [PASS] OK{suffix}")

def fail(msg: str) -> None:
    print(f"    [FAIL] {msg}")


# ---- Test Cases ----

def test_module_imports():
    """Verify all expected module attributes are present."""
    test("Module import")

    # app_utils
    assert hasattr(sys.modules["app_utils"], "is_torch_installed")
    assert hasattr(sys.modules["app_utils"], "is_torch_cuda_available")
    assert hasattr(sys.modules["app_utils"], "get_dependency_status")

    # hw_detect
    assert hasattr(sys.modules["hw_detect"], "detect_hardware")
    assert hasattr(sys.modules["hw_detect"], "format_detection_report")
    assert hasattr(sys.modules["hw_detect"], "resolve_pytorch_cuda_suffix")

    # env_config
    assert hasattr(sys.modules["env_config"], "test_all_mirrors")
    assert hasattr(sys.modules["env_config"], "find_best_mirrors")
    assert hasattr(sys.modules["env_config"], "get_install_command")
    assert hasattr(sys.modules["env_config"], "parse_pip_progress")
    assert hasattr(sys.modules["env_config"], "run_pip_install")

    ok("All expected module attributes present")


def test_hardware_detection():
    """Test hardware detection function."""
    test("Hardware detection")
    info = detect_hardware()
    assert isinstance(info, dict)
    assert "gpu_name" in info
    assert "torch_installed" in info

    print(f"    GPU: {info.get('gpu_name')} | "
          f"CUDA Driver: {info.get('cuda_driver_ver')}")

    # Torch info
    if info["torch_installed"]:
        print(f"    Torch: {info['torch_ver']} | "
              f"CUDA avail: {info['torch_cuda_available']} | "
              f"chatterbox: {info.get('chatterbox_ver', 'N/A')}")
    else:
        print(f"    Torch: NOT INSTALLED")

    # Format report
    report = format_detection_report(info)
    assert "Hardware" in report
    assert "GPU" in report

    ok()


def test_cuda_resolution():
    """Test CUDA suffix resolution."""
    test("CUDA version resolution")

    # Basic mappings
    assert resolve_pytorch_cuda_suffix("12.6", "2.6.0") == "126"
    assert resolve_pytorch_cuda_suffix("12.4", "2.6.0") == "124"
    assert resolve_pytorch_cuda_suffix("11.8", "2.6.0") == "118"

    # cu128 requires torch >= 2.7.0, so with torch 2.6.0 it falls back to 126
    assert resolve_pytorch_cuda_suffix("12.8", "2.6.0") == "126"

    # Invalid input
    result = resolve_pytorch_cuda_suffix("invalid", "2.6.0")
    assert result in ("124", "121", "118", "126", "128")

    ok()


def test_mirror_testing():
    """Test mirror speed testing."""
    test("Mirror speed testing")

    # Test all mirrors
    results = test_all_mirrors(PYPI_MIRRORS)
    assert isinstance(results, list)
    assert len(results) >= 1, "At least one mirror should be reachable"

    fastest = results[0]
    print(f"    Fastest PyPI: {fastest[0]} -> {fastest[1]}")

    # Test PyTorch index
    from env_config import _test_single_mirror
    pt_latency = _test_single_mirror(
        "https://download.pytorch.org/whl/cu126"
    )
    if pt_latency is not None:
        print(f"    PyTorch index: {pt_latency:.0f} ms")

    ok()


def test_install_command():
    """Test install command generation."""
    test("Install command generation")

    cmd_normal = get_install_command(
        python_exe="python",
        torch_version="2.6.0",
        cuda_suffix="126",
        pypi_mirror_url="https://mirrors.aliyun.com/pypi/simple/",
        force_reinstall=False,
    )
    assert "pip install" in cmd_normal
    assert "torch==2.6.0" in cmd_normal
    assert "torchaudio==2.6.0" in cmd_normal
    assert "--index-url" in cmd_normal
    assert "--extra-index-url" in cmd_normal
    print(f"    Normal:     cmd length={len(cmd_normal)}")

    cmd_force = get_install_command(
        python_exe="python",
        torch_version="2.6.0",
        cuda_suffix="128",
        pypi_mirror_url="https://pypi.tuna.tsinghua.edu.cn/simple",
        force_reinstall=True,
    )
    assert "--force-reinstall" in cmd_force
    assert "cu128" in cmd_force
    print(f"    Force:      cmd length={len(cmd_force)}")

    # CUDA already available → still generates command (caller decides)
    ok()


def test_dependency_status():
    """Test dependency status reporting."""
    test("Dependency status")

    deps = get_dependency_status()
    assert "torch_installed" in deps
    assert "chatterbox_installed" in deps
    assert "python_exe" in deps
    assert "python_ver" in deps
    print(f"    torch installed: {deps['torch_installed']}")
    print(f"    chatterbox installed: {deps['chatterbox_installed']}")

    ok()


def test_torch_version_extraction():
    """Test required torch version extraction."""
    test("Torch version extraction")

    ver = get_required_torch_version()
    assert isinstance(ver, str)
    assert "." in ver
    print(f"    Required torch version: {ver}")

    ok()


def test_progress_parsing():
    """Test pip progress parsing."""
    test("Progress parsing")

    # Download progress line
    result = parse_pip_progress("  45%|████▌     | 1.14G/2.53G [00:15<00:18, 76.0MB/s]")
    assert result == "Download progress: 45%"

    # Downloading header
    result2 = parse_pip_progress(
        "Downloading torch-2.6.0+cu126-cp313-cp313-win_amd64.whl (2496.3 MB)"
    )
    assert result2 is not None
    assert "Downloading" in result2
    assert "2496" in result2

    # Non-progress line
    result3 = parse_pip_progress("  Installing collected packages: torch, torchaudio")
    assert result3 is None

    ok()


def test_pip_command_format():
    """Test pip command format is valid."""
    test("Pip command format")

    cmd = get_install_command(
        python_exe="C:\\venv\\Scripts\\python.exe",
        torch_version="2.6.0",
        cuda_suffix="126",
        pypi_mirror_url="https://mirrors.aliyun.com/pypi/simple/",
        force_reinstall=True,
    )

    # Must have key components
    assert "pip install" in cmd
    assert "torch==2.6.0" in cmd
    assert "torchaudio==2.6.0" in cmd
    assert "--force-reinstall" in cmd

    # Index ordering is correct (CUDA first, mirror fallback)
    idx_pos = cmd.index("--index-url")
    extra_pos = cmd.index("--extra-index-url")
    assert idx_pos < extra_pos, "CUDA index must come before fallback mirror"

    ok()


def test_audio_output_dir():
    """Test output directory exists."""
    test("Audio output dir")

    from gui_app import OUTPUT_DIR
    existed = OUTPUT_DIR.exists()
    assert OUTPUT_DIR.exists()
    print(f"    Output dir: {OUTPUT_DIR} | existed before={existed}")

    ok()


def test_gui_instantiation():
    """Test that TTSApp can be created (import-level, no mainloop)."""
    test("GUI instantiation")

    import gui_app
    root = tk.Tk()
    root.withdraw()  # hide window

    try:
        app = gui_app.TTSApp(root)

        # Check key widgets exist
        assert hasattr(app, "history_text")
        assert hasattr(app, "input_text")
        assert hasattr(app, "send_btn")
        print(f"    Widgets: history={app.history_text is not None}, "
              f"input={app.input_text is not None}, send={app.send_btn is not None}")

        # Check toolbar widgets
        assert hasattr(app, "btn_detect")
        assert hasattr(app, "btn_configure")
        assert hasattr(app, "device_combo")
        assert hasattr(app, "dep_label")
        print(f"    Toolbar: detect={app.btn_detect is not None}, "
              f"config={app.btn_configure is not None}, "
              f"device={app.device_combo is not None}, "
              f"deps={app.dep_label is not None}")
    finally:
        root.destroy()

    ok()


def test_device_decision():
    """Test device decision logic."""
    test("Device decision logic")

    # GPU available, no preference → GPU
    assert decide_device(True) == "cuda"

    # GPU available, prefer CPU → CPU
    assert decide_device(True, "cpu") == "cpu"

    # GPU available, prefer GPU → GPU
    assert decide_device(True, "cuda") == "cuda"

    # GPU NOT available, prefer GPU → CPU (fallback)
    assert decide_device(False, "cuda") == "cpu"

    # GPU NOT available, no preference → CPU
    assert decide_device(False) == "cpu"

    print(f"    Device: cpu (CUDA available: {is_torch_cuda_available()})")

    ok()


# ---- Main ----

if __name__ == "__main__":
    t_start = time.perf_counter()

    print("=" * 60)
    print("  Core Utilities")
    print("=" * 60)

    test_module_imports()
    test_hardware_detection()
    test_cuda_resolution()
    test_mirror_testing()
    test_install_command()
    test_dependency_status()
    test_torch_version_extraction()
    test_progress_parsing()
    test_pip_command_format()
    test_audio_output_dir()
    test_gui_instantiation()
    test_device_decision()

    elapsed = time.perf_counter() - t_start

    print()
    print("=" * 60)
    print(f"  Results: {passed} passed, {total - passed} failed, 0 skipped ({elapsed:.1f}s)")
    print("=" * 60)

    if passed != total:
        sys.exit(1)
