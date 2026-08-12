"""Generate synthetic demo images for evaluator walkthroughs.

Produces four images in assets/sample_images/:

    1. clean_text.png      - crisp, high-contrast printed text
    2. rotated_text.png    - text rotated ~8 degrees (tests deskewing)
    3. shadowed_text.png   - uneven lighting gradient (tests thresholding)
    4. objects_scene.png   - simple synthetic shapes for a detection demo

These are generated procedurally with OpenCV (no external downloads
required) so the project is fully self-contained and reproducible.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running as `python scripts/generate_sample_images.py` from the
# repository root without needing to set PYTHONPATH manually.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from app.core.config import SAMPLE_IMAGES_DIR


def _clean_text_image() -> np.ndarray:
    img = np.full((220, 700, 3), 255, dtype=np.uint8)
    cv2.putText(img, "AI VISION LAB", (40, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (10, 10, 10), 3)
    cv2.putText(img, "Clean OCR Demo Text", (40, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 2)
    return img


def _rotated_text_image(angle: float = 8.0) -> np.ndarray:
    img = _clean_text_image()
    h, w = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    rotated = cv2.warpAffine(
        img, matrix, (w, h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255)
    )
    return rotated


def _shadowed_text_image() -> np.ndarray:
    img = np.full((220, 700, 3), 255, dtype=np.uint8)
    cv2.putText(img, "SHADOWED TEXT SAMPLE", (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (20, 20, 20), 3)
    cv2.putText(img, "Uneven lighting test case", (30, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)

    # Build a diagonal lighting gradient and darken one side of the image
    # to simulate a shadow, which challenges global thresholding.
    h, w = img.shape[:2]
    gradient = np.tile(np.linspace(0.35, 1.0, w), (h, 1)).astype(np.float32)
    gradient = cv2.merge([gradient, gradient, gradient])
    shadowed = (img.astype(np.float32) * gradient).astype(np.uint8)
    return shadowed


def _objects_scene_image() -> np.ndarray:
    """A simple synthetic scene with distinct shapes for a detection demo.

    Note: MobileNet-SSD (VOC-20) is trained on real photographs, so these
    procedural shapes are a *layout* demo for the pipeline/UI, not a
    guaranteed high-confidence detection case - a real photo of a person,
    car, or another VOC class is recommended for a genuine detection demo.
    """
    img = np.full((400, 600, 3), 235, dtype=np.uint8)
    cv2.rectangle(img, (40, 40), (220, 220), (90, 140, 200), -1)
    cv2.circle(img, (420, 130), 90, (80, 180, 90), -1)
    cv2.rectangle(img, (300, 260), (560, 370), (60, 60, 200), -1)
    return img


def generate_all() -> list[str]:
    SAMPLE_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "clean_text.png": _clean_text_image(),
        "rotated_text.png": _rotated_text_image(),
        "shadowed_text.png": _shadowed_text_image(),
        "objects_scene.png": _objects_scene_image(),
    }
    written = []
    for filename, image in outputs.items():
        path = SAMPLE_IMAGES_DIR / filename
        cv2.imwrite(str(path), image)
        written.append(str(path))
    return written


if __name__ == "__main__":
    paths = generate_all()
    print("Generated sample images:")
    for p in paths:
        print(f"  - {p}")
