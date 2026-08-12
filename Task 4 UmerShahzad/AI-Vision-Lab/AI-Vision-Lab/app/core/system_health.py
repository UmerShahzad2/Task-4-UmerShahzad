"""System health checks for the Streamlit "System Health" page.

Every check inspects the real runtime environment - nothing is
hardcoded to always show READY.
"""

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass
from enum import Enum


class HealthState(str, Enum):
    READY = "READY"
    WARNING = "WARNING"
    ERROR = "ERROR"


@dataclass(frozen=True)
class HealthCheck:
    name: str
    state: HealthState
    detail: str


def _check_python() -> HealthCheck:
    version = sys.version.split()[0]
    ok = sys.version_info >= (3, 9)
    return HealthCheck(
        "Python", HealthState.READY if ok else HealthState.WARNING,
        f"Python {version}" + ("" if ok else " (3.9+ recommended)"),
    )


def _check_module(display_name: str, module_name: str) -> HealthCheck:
    try:
        module = importlib.import_module(module_name)
        version = getattr(module, "__version__", "installed")
        return HealthCheck(display_name, HealthState.READY, f"{display_name} {version}")
    except ImportError:
        return HealthCheck(
            display_name, HealthState.ERROR,
            f"{display_name} is not installed. Run: pip install -r requirements.txt",
        )


def _check_tesseract() -> HealthCheck:
    from app.ocr.engine import is_tesseract_available
    import pytesseract

    if is_tesseract_available():
        try:
            version = str(pytesseract.get_tesseract_version())
        except Exception:
            version = "unknown version"
        return HealthCheck("Tesseract OCR", HealthState.READY, f"Tesseract {version} found on PATH")
    return HealthCheck(
        "Tesseract OCR", HealthState.ERROR,
        "Tesseract binary not found. Install it and ensure it is on your "
        "system PATH (see README > Tesseract setup).",
    )


def _check_mobilenet_model() -> HealthCheck:
    from app.detection.mobilenet_ssd import model_files_present

    if model_files_present():
        return HealthCheck(
            "MobileNet-SSD Model", HealthState.READY,
            "Prototxt and caffemodel found in /models.",
        )
    return HealthCheck(
        "MobileNet-SSD Model", HealthState.WARNING,
        "Model files missing from /models - Object Detection mode will "
        "be unavailable until they are downloaded (see README).",
    )


def run_all_checks() -> list[HealthCheck]:
    """Run every health check and return the results in display order."""
    checks = [
        _check_python(),
        _check_module("OpenCV", "cv2"),
        _check_module("NumPy", "numpy"),
        _check_module("pytesseract", "pytesseract"),
        _check_tesseract(),
        _check_mobilenet_model(),
        _check_module("Streamlit", "streamlit"),
    ]
    return checks


def overall_state(checks: list[HealthCheck]) -> HealthState:
    if any(c.state == HealthState.ERROR for c in checks):
        return HealthState.ERROR
    if any(c.state == HealthState.WARNING for c in checks):
        return HealthState.WARNING
    return HealthState.READY
