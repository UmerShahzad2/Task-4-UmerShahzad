"""Central, environment-relative configuration for AI Vision Lab.

No absolute local paths are used anywhere in the project - every path is
derived from the location of this file, so the project can be cloned to
any machine and run without edits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


# ---------------------------------------------------------------------------
# Base paths (all relative to the repository root)
# ---------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = APP_DIR.parent

MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "assets"
SAMPLE_IMAGES_DIR = ASSETS_DIR / "sample_images"
LOGS_DIR = PROJECT_ROOT / "logs"
EXPORTS_DIR = PROJECT_ROOT / "exports"

# ---------------------------------------------------------------------------
# MobileNet-SSD (Caffe) model files
# ---------------------------------------------------------------------------
MOBILENET_PROTOTXT = MODELS_DIR / "MobileNetSSD_deploy.prototxt"
MOBILENET_WEIGHTS = MODELS_DIR / "MobileNetSSD_deploy.caffemodel"

MOBILENET_SSD_CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow", "diningtable", "dog", "horse",
    "motorbike", "person", "pottedplant", "sheep", "sofa", "train",
    "tvmonitor",
]

# ---------------------------------------------------------------------------
# Validation / confidence configuration
# ---------------------------------------------------------------------------
CONFIDENCE_THRESHOLD_DEFAULT = 80.0  # percent, required by Project 4 spec
DETECTION_CONFIDENCE_DEFAULT = 0.5   # 0..1 scale used by the DNN module

MAX_UPLOAD_SIZE_MB = 15
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
SUPPORTED_MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}

# ---------------------------------------------------------------------------
# OCR configuration
# ---------------------------------------------------------------------------
TESSERACT_DEFAULT_LANG = "eng"
# Candidate Page Segmentation Modes tried by the "Smart OCR" engine.
TESSERACT_PSM_CANDIDATES = [6, 3, 11, 4]


@dataclass(frozen=True)
class AppMetadata:
    name: str = "AI Vision Lab"
    subtitle: str = "Intelligent Image & Text Recognition"
    project_name: str = "DecodeLabs Artificial Intelligence Project 4 — Industrial Training Kit"
    version: str = "1.0.0"
    technologies: tuple = field(
        default_factory=lambda: (
            "Python", "OpenCV", "OpenCV DNN", "pytesseract",
            "Tesseract OCR", "MobileNet-SSD", "NumPy", "Streamlit",
        )
    )


APP_METADATA = AppMetadata()


def ensure_runtime_directories() -> None:
    """Create writable runtime directories if they do not already exist."""
    for directory in (LOGS_DIR, EXPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
