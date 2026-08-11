"""Centralized logging configuration for the Chatterbox TTS GUI application.

Provides a shared logger with consistent formatting across all modules.
Logs are written to both stderr (for terminal debugging) and a rotating
file (for post-mortem analysis).

Usage in other modules:
    from logger_config import get_logger
    log = get_logger(__name__)
    log.info("User clicked Detect Config")
"""

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

# Log file location (alongside gui_app.py)
LOG_FILE = Path(__file__).parent / "app.log"
MAX_LOG_SIZE = 2 * 1024 * 1024  # 2 MB
BACKUP_COUNT = 3

# Module-level cache
_loggers: dict[str, logging.Logger] = {}
_initialized = False


def _init_root_logger():
    """Initialize the root logger with stderr + file handlers (once)."""
    global _initialized
    if _initialized:
        return
    _initialized = True

    root = logging.getLogger("chatterbox_gui")
    root.setLevel(logging.DEBUG)

    # stderr handler — real-time debugging
    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setLevel(logging.DEBUG)
    stream_fmt = logging.Formatter(
        fmt="[%(asctime)s %(levelname)-5s %(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    stream_handler.setFormatter(stream_fmt)
    root.addHandler(stream_handler)

    # Rotating file handler — persistent log for post-mortem analysis
    try:
        file_handler = RotatingFileHandler(
            LOG_FILE, maxBytes=MAX_LOG_SIZE, backupCount=BACKUP_COUNT, encoding="utf-8"
        )
        file_handler.setLevel(logging.DEBUG)
        file_fmt = logging.Formatter(
            fmt="[%(asctime)s %(levelname)-5s %(name)s:%(lineno)d] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler.setFormatter(file_fmt)
        root.addHandler(file_handler)
    except Exception:
        # File logging is best-effort; never crash because of log file issues
        pass


def get_logger(name: str) -> logging.Logger:
    """Return a named logger under the 'chatterbox_gui' hierarchy.

    On first call, initializes the root logger with stderr + file handlers.
    Subsequent calls return cached loggers by name.
    """
    _init_root_logger()
    if name not in _loggers:
        _loggers[name] = logging.getLogger(f"chatterbox_gui.{name}")
    return _loggers[name]
